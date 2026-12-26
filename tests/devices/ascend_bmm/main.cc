#include "../ascend_common/device_fixture.h"
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Gemm = contracts::Gemm;
constexpr auto fp32 = DataType::kFloat32;
constexpr std::size_t length = 4096, depth = 72;

template <class F> void reject(F call) {
  try {
    call();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("accepted an invalid batched GEMM binding");
}

// The bridge submits the two packed FP32 inputs through Gemm. Exercise a
// full score matrix but download one stripe at a time, including both guards.
struct Scores {
  std::size_t elements;
  float *data;
  explicit Scores(std::size_t heads) : elements(heads * length * length) {
    void *p = nullptr;
    check(rt::Malloc(&p, (elements + 2) * sizeof(float)), "allocate scores");
    data = static_cast<float *>(p);
  }
  ~Scores() { rt::Free(data); }
  Scores(const Scores &) = delete;
  Scores &operator=(const Scores &) = delete;

  void poison(rt::Stream stream) const {
    check(rt::MemsetAsync(data, 0xff, (elements + 2) * sizeof(float), stream), "poison scores");
  }

  static bool intact(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits == 0xffffffffu;
  }

  void verify(rt::Stream stream, std::size_t offset, const std::vector<float> &keys,
              bool special) const {
    constexpr std::size_t stripe = 256 * length;
    std::vector<float> host(stripe + 2);
    for (std::size_t start = 0; start < elements; start += stripe) {
      const auto first = start == 0 ? 0 : offset;
      const auto last = start + stripe == elements ? 2 : offset;
      check(rt::MemcpyAsync(host.data(), data + start + first,
                            (stripe + last - first) * sizeof(float), rt::kMemcpyDeviceToHost,
                            stream), "read score stripe");
      check(rt::StreamSynchronize(stream), "finish score stripe");
      for (auto j = first; j < offset; ++j)
        require(intact(host[j - first]), "modified prefix");
      for (auto j = offset; j < last; ++j)
        require(intact(host[stripe + j - first]), "modified suffix");
      for (std::size_t i = 0; i < stripe; i += length) {
        const auto row = (start + i) / length;
        const auto head = row / length;
        const auto lane = (row + offset) % depth;
        const auto *ref = keys.data() + offset + (head * depth + lane) * length;
        const auto *actual = host.data() + offset - first + i;
        for (std::size_t j = 0; j < length; ++j) {
          if (special && row < 3) {
            require(row == 0 ? std::isnan(actual[j])
                             : std::isinf(actual[j]) && std::signbit(actual[j]) == (row == 2),
                    "wrong non-finite score");
          } else {
            require(actual[j] == ref[j], "wrong FP32 score");
          }
        }
      }
    }
  }
};

void exercise(Device device, std::size_t heads) {
  Stream stream, other;
  Context ctx(device), foreign(device);
  ctx.stream = stream.value;
  foreign.stream = other.value;
  const auto count = heads * length * depth;
  std::vector<float> q(count + 2), k(count + 2);
  Buffer<float> a(stream.value, q), b(stream.value, k);
  Scores scores(heads);
  auto bind = [&](std::size_t off) {
    auto view = [&](const Buffer<float> &buffer, Tensor::Shape shape) {
      auto storage = buffer.view(device, {count + 2}, fp32);
      return Tensor(static_cast<float *>(storage.data()) + off, shape, fp32, device);
    };
    return Gemm::Args{view(a, {heads, length, depth}), view(b, {heads, depth, length}),
                      Tensor(scores.data + off, {heads, length, length}, fp32, device)};
  };
  Gemm::Attrs attrs;
  attrs.full_fp32 = true;
  attrs.alpha = 1.f;
  auto plan = functional::prepare_gemm_args(ctx, bind(0), attrs);
  require(plan.provider_id() == std::string("pilot.ascend.gemm.0:") + Gemm::hash,
          "unexpected Ascend GEMM provider");
  for (std::size_t off : {0, 1}) {
    auto args = bind(off);
    std::fill(q.begin(), q.end(), 0.f);
    for (std::size_t row = 0; row < heads * length; ++row)
      q[off + row * depth + (row + off) % depth] = 1.f;
    if (off) {
      q[off + 1] = std::numeric_limits<float>::quiet_NaN();
      q[off + depth + 2] = std::numeric_limits<float>::infinity();
      q[off + 2 * depth + 3] = -std::numeric_limits<float>::infinity();
    }
    // Low mantissa bits distinguish full FP32 from reduced input precision.
    for (std::size_t i = 0; i < count; ++i)
      k[off + i] = 1.f + float((i + 17 * off) % 65521) * 0x1p-22f;
    auto upload = [&](const Buffer<float> &buffer, const std::vector<float> &v) {
      check(rt::MemcpyAsync(buffer.view(device, {count + 2}, fp32).data(), v.data(),
                            v.size() * sizeof(float), rt::kMemcpyHostToDevice, stream.value),
            "upload inputs");
    };
    upload(a, q);
    upload(b, k);
    scores.poison(stream.value);
    reject([&] { plan.call(foreign, args); });
    for (auto *input : {&args.a, &args.b}) {
      auto overlap = args;
      overlap.y.data() = static_cast<float *>(input->data()) + 1;
      reject([&] { plan.call(ctx, overlap); });
    }
    for (int i = 0; i < 3; ++i) {
      auto invalid = args;
      auto &ptr = (i == 0 ? invalid.a : i == 1 ? invalid.b : invalid.y).data();
      ptr = static_cast<char *>(ptr) + 1;
      reject([&] { plan.call(ctx, invalid); });
    }
    auto changed = attrs;
    changed.alpha = 0.5f;
    reject([&] { plan.run(ctx, args, changed); });
    plan.call(ctx, args);
    scores.verify(stream.value, off, k, off != 0);
    auto actual = a.read();
    require(std::memcmp(q.data(), actual.data(), q.size() * sizeof(float)) == 0,
            "modified queries");
    b.compare(k);
    std::cout << "PASS FP32 heads=" << heads << " offset=" << off << '\n';
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass the device index for a FullFp32 Ascend910B2C build");
    const auto device = select_device(std::stoi(argv[1]));
    exercise(device, 16);
    exercise(device, 8);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
