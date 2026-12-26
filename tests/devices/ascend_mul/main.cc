#include <infini/ops/contracts/mul.h>
#include "../ascend_common/device_fixture.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using C = contracts::Mul;
const Policy tiled{"ascend_vector.ascend.arithmetic.mul.tiled"};
const Policy baseline{std::string("pilot.ascend.mul.0:") + C::hash};

void protocol(const Context &ctx) {
  const auto type = DataType::kFloat32;
  auto stream = static_cast<rt::Stream>(ctx.stream);
  Buffer<float> a(stream, {1, -2, 3, 4}), b(stream, {3, -4}), c(stream, {-2, 1});
  Buffer<float> out(stream, {0, 0, 0, 0, -1}), next(stream, {0, 0, 0, 0});
  auto x = a.view(ctx.device, {2, 2}, type);
  auto y = b.view(ctx.device, {2}, type);
  auto z = out.view(ctx.device, {2, 2}, type);
  auto w = next.view(ctx.device, {2, 2}, type);
  auto new_y = c.view(ctx.device, {2}, type);
  auto padded = Tensor(z.data(), {2, 2}, type, ctx.device, {3, 1});
  auto partial = Tensor(static_cast<float *>(z.data()) + 1, {2, 2}, type, ctx.device);
  auto column = b.view(ctx.device, {2, 1}, type);
  auto fallback = functional::prepare_mul_args(ctx, {x, y, padded}, {}, {});
  require(fallback.provider_id() == baseline.provider_id, "default route changed");
  require(!functional::can_prepare_mul(ctx, {x, y, padded}, {}, tiled) &&
          !functional::can_prepare_mul(ctx, {z, y, partial}, {}, tiled) &&
          !functional::can_prepare_mul(ctx, {x, column, z}, {}, tiled) &&
          !functional::can_prepare_mul(ctx, {x, y, x}, {}, tiled) &&
          !functional::can_prepare_mul(ctx, {x, y, y}, {}, tiled) &&
          !functional::can_prepare_mul(Context(ctx.device), {x, y, z}, {}, tiled),
          "unexpected qualification");
  auto plan = functional::prepare_mul_args(ctx, {x, y, z}, {}, tiled);
  plan.run(ctx, {x, y, z});
  plan.run(ctx, {x, new_y, w});
  out.compare({3, 8, 9, -16, -1});
  next.compare({-2, -2, -6, 4});
  bool rejected = false;
  try { plan.run(ctx, {x, y, x}); }
  catch (const std::exception &) { rejected = true; }
  require(rejected, "rebound exact alias accepted");
  a.compare({1, -2, 3, 4});
  Stream second;
  Context other(ctx.device);
  other.stream = second.value;
  plan.run(other, {x, new_y, z});
  check(rt::StreamSynchronize(second.value), "rebound stream");
  out.compare({-2, -2, -6, 4, -1});
  std::cout << "PASS protocol, rebind, fallback and negatives\n";
}
// Synchronous transfers keep pageable host vectors outside the timed region.
struct Storage {
  struct Free { void operator()(void *p) const { rt::Free(p); } };
  std::unique_ptr<void, Free> memory;
  explicit Storage(size_t bytes) {
    if (!bytes) return;
    void *p = nullptr;
    check(rt::Malloc(&p, bytes), "allocate");
    memory.reset(p);
  }
  template<class T> explicit Storage(const std::vector<T> &v) : Storage(v.size() * sizeof(T)) {
    check(rt::Memcpy(memory.get(), v.data(), v.size() * sizeof(T), rt::kMemcpyHostToDevice), "upload");
  }
};

template<class T> float decode(T word) {
  uint32_t bits = uint32_t(word) << (sizeof(T) == 2 ? 16 : 0);
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

template<class T> T encode(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(f));
  if constexpr (sizeof(T) == 4) return bits;
  if (std::isnan(f)) return 0x7fc0;
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

template<class T> void compare(const Storage &buf, const std::vector<T> &expected) {
  std::vector<T> actual(expected.size());
  check(rt::Memcpy(actual.data(), buf.memory.get(), actual.size() * sizeof(T),
                   rt::kMemcpyDeviceToHost), "download");
  for (size_t i = 0; i < actual.size(); ++i) {
    if (actual[i] == expected[i] ||
        (std::isnan(decode(actual[i])) && std::isnan(decode(expected[i])))) continue;
    throw std::runtime_error("mismatch at " + std::to_string(i) +
        " got bits " + std::to_string(actual[i]) + " expected " + std::to_string(expected[i]));
  }
}

template<class T>
void exercise(const Context &ctx, size_t rows, size_t width, const std::string &layout,
              bool timed, bool special = false) {
  constexpr auto type = sizeof(T) == 2 ? DataType::kBFloat16 : DataType::kFloat32;
  const bool packed = layout == "packed", row = layout == "row" || layout == "reverse";
  const bool expanded = layout == "expanded";
  const size_t n = rows * width, pitch = packed ? 2 * width : width;
  const size_t offset = timed ? 0 : 1;
  std::cout << "CASE " << (sizeof(T) == 2 ? "bf16" : "fp32") << ' '
            << rows << ' ' << width << ' ' << layout << std::endl;
  std::vector<T> a(offset + rows * pitch + 17, 0x5a5a);
  std::vector<T> b(offset + (row || expanded ? width : n) + 17, 0x5a5a);
  std::vector<T> ref(offset + n + 17, 0x5a5a);
  Storage old(ref), fresh(ref);
  uint32_t seed = 32987;
  auto value = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return encode<T>((int(seed >> 8) - 8388608) / 1111173.0f);
  };
  for (size_t i = 0; i < (row || expanded ? width : n); ++i) b[offset + i] = value();
  for (size_t i = 0; i < n; ++i) {
    auto &x = a[offset + (i / width) * pitch + i % width];
    auto &y = b[offset + (row || expanded ? i % width : i)];
    x = value();
    if (special) {
      const float cases[] = {0.f, -0.f, INFINITY, -INFINITY, NAN, 1.f, -1.5f,
                             1.0078125f, 1.0234375f, 0x1p-126f, 0x1p126f};
      x = encode<T>(cases[i % 11]);
      y = encode<T>(cases[(i / 11) % 11]);
    }
    // The exact product of two finite FP32 values fits a double. Round
    // to FP32 first, then to the specified storage precision.
    ref[offset + i] = encode<T>(float(double(decode(x)) * double(decode(y))));
  }
  Storage left(a), right(b);
  auto ptr = [&](const Storage &s) { return static_cast<T *>(s.memory.get()) + offset; };
  Tensor x(ptr(left), {rows, width}, type, ctx.device, {ptrdiff_t(pitch), 1});
  Tensor y(ptr(right), row ? Tensor::Shape{width} : Tensor::Shape{rows, width}, type,
           ctx.device, row ? Tensor::Strides{1} : Tensor::Strides{expanded ? 0 : ptrdiff_t(width), 1});
  Tensor z(ptr(old), {rows, width}, type, ctx.device);
  Tensor w(ptr(fresh), {rows, width}, type, ctx.device);
  const auto &lhs = layout == "reverse" ? y : x;
  const auto &rhs = layout == "reverse" ? x : y;
  C::Args first{lhs, rhs, z}, second{lhs, rhs, w};
  auto base = functional::prepare_mul_args(ctx, first, {}, baseline);
  require(base.provider_id() == baseline.provider_id, "unexpected baseline");
  Context original = ctx;
  const size_t bytes = base.workspace_size_in_bytes();
  Storage workspace(bytes ? bytes + 255 : 0);
  if (bytes) {
    original.workspace = reinterpret_cast<void *>(
        (reinterpret_cast<uintptr_t>(workspace.memory.get()) + 255) & ~uintptr_t(255));
    original.workspace_size_in_bytes = bytes;
  }
  auto measure = [&](auto &plan, const Context &context, const C::Args &args, int batch) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (int i = 0; i < batch; ++i) plan.run(context, args);
    check(rt::StreamSynchronize(static_cast<rt::Stream>(context.stream)), "finish Mul");
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / batch;
  };
  measure(base, original, first, 1);
  compare(old, ref);
  std::cout << "BASE_OK workspace=" << bytes << std::endl;
  auto candidate = functional::prepare_mul_args(ctx, second, {}, tiled);
  require(candidate.provider_id() == tiled.provider_id && !candidate.workspace_size_in_bytes() &&
          !candidate.capture_safe(), "unexpected Mul candidate or resources");
  measure(candidate, ctx, second, 1);
  compare(fresh, ref);
  std::cout << "TILED_OK workspace=0" << std::endl;
  if (!timed) {
    compare(left, a);
    compare(right, b);
    return;
  }
  std::vector<double> before, after;
  constexpr int batch = 8;
  for (int i = -4; i < 21; ++i) {
    double u, v;
    if (i % 2) {
      u = measure(base, original, first, batch);
      v = measure(candidate, ctx, second, batch);
    } else {
      v = measure(candidate, ctx, second, batch);
      u = measure(base, original, first, batch);
    }
    if (i >= 0) {
      before.push_back(u);
      after.push_back(v);
    }
  }
  compare(old, ref);
  compare(fresh, ref);
  auto report = [](const std::string &id, const std::vector<double> &samples) {
    std::cout << "RAW_US " << id;
    for (auto us : samples) std::cout << ' ' << us;
    std::cout << std::endl;
  };
  report(base.provider_id(), before);
  report(candidate.provider_id(), after);
}

template<class T> void regression(const Context &ctx) {
  exercise<T>(ctx, 1, 121, "dense", false, true);
  exercise<T>(ctx, 5, 17, "reverse", false);
  exercise<T>(ctx, 41, 7679, "expanded", false);
  exercise<T>(ctx, 2, 7680, "row", false);
  exercise<T>(ctx, 19, 15361, "row", false);
  exercise<T>(ctx, 81, 16, "row", false);
  exercise<T>(ctx, 3, 7681, "packed", false);
  exercise<T>(ctx, 37, 256, "packed", false);
  exercise<T>(ctx, 8, 7681, "row", false);
  exercise<T>(ctx, 2, 307201, "row", false);
  for (auto rows : {316, 330, 1025, 4096})
    for (auto width : {1024, 1152, 4096, 11008})
      for (auto layout : {"dense", "row"}) exercise<T>(ctx, rows, width, layout, true);
  exercise<T>(ctx, 330, 4096, "packed", true);
  exercise<T>(ctx, 1025, 1024, "packed", true);
  exercise<T>(ctx, 316, 11008, "packed", true);
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "expected isolated device index");
    Context ctx(select_device(std::stoi(argv[1])));
    Stream stream;
    ctx.stream = stream.value;
    regression<uint16_t>(ctx);
    regression<uint32_t>(ctx);
    protocol(ctx);
    std::cout << "PASS Mul device regression and paired measurements" << std::endl;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
