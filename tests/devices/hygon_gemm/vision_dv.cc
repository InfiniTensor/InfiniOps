#include <infini/ops/contracts/gemm.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Stride = Tensor::Stride;
constexpr std::size_t tokens = 1025;
constexpr auto fp32 = DataType::kFloat32;

float *at(Buffer &buffer, int offset) {
  return static_cast<float *>(buffer.data.get()) + offset;
}

void exercise(Device device, std::size_t heads, std::size_t width, bool transpose) {
  const auto count = heads * tokens * width;
  std::vector<float> a(heads * tokens * tokens + 17, -55.f);
  std::vector<float> b(count + 17, -55.f), packed(b), empty(b);
  Buffer x(a), w(b), dense(packed), result(empty), reference(empty);
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.handle;
  functional::GemmAttrs attrs;
  attrs.trans_a = transpose;
  auto matrix = [&](int offset, bool flag) {
    return Tensor(at(x, offset), {heads, tokens, tokens}, fp32, device,
                  {Stride(tokens * tokens), flag ? Stride(tokens) : 1, flag ? 1 : Stride(tokens)});
  };
  auto left = [&](int offset) { return matrix(offset, transpose); };
  auto right = [&](int offset) {
    return Tensor(at(w, offset), {heads, tokens, width}, fp32, device,
                  {Stride(width), Stride(heads * width), 1});
  };
  auto rows = [&](Buffer &buf, int offset) {
    return Tensor(at(buf, offset), {heads, tokens, width}, fp32, device);
  };
  const auto supports = [&](const Tensor &lhs, const Tensor &rhs, const Tensor &out) {
    return bool(functional::can_prepare_gemm(ctx, {lhs, rhs, out}, attrs));
  };
  const auto y = rows(result, 8);
  // Reproduce the bridge's one-sided packing decision. Always cross-check
  // against packed dO with the opposite representation of the transpose.
  const bool direct = supports(left(8), right(8), y);
  std::cout << "width=" << width << " trans_a=" << transpose << " direct=" << direct << '\n';
  auto operand = [&](int offset) { return direct ? right(offset) : rows(dense, offset); };
  auto plan = functional::prepare_gemm(ctx, left(8), operand(8), y, attrs);
  require(plan.workspace_size_in_bytes() == 0, "unexpected dV workspace");
  auto other = attrs;
  other.trans_a = !transpose;
  auto baseline = functional::prepare_gemm(ctx, matrix(8, !transpose), rows(dense, 8),
                                           rows(reference, 8), other);
  std::mt19937 rng(143);
  for (int trial : {0, 1, 2}) {
    const int offset = 8 + trial % 2;
    // Return the thread-local BLAS handle to the default stream before
    // the two nonblocking streams leave scope.
    ctx.stream = trial == 2 ? nullptr : (trial ? second.handle : first.handle);
    for (auto &v : a)
      v = trial ? static_cast<float>(static_cast<int>(rng())) * 0x1p-31f : 0.f;
    // A cyclic permutation exposes the direction of the transpose exactly,
    // including the wrap from token 1024 to the first output row.
    for (std::size_t h = 0; h < heads; ++h)
      for (std::size_t t = 0; t < tokens; ++t) {
        if (!trial) a[offset + (h * tokens + t) * tokens + (t + 1) % tokens] = 1.f;
        for (std::size_t c = 0; c < width; ++c) {
          const float value = static_cast<float>(static_cast<int>(rng())) * 0x1p-31f;
          b[offset + (t * heads + h) * width + c] = value;
        }
      }
    if (trial == 2) {
      const auto inf = std::numeric_limits<float>::infinity();
      const float special[] = {0.f, -0.f, inf, -inf, std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::denorm_min(), 0x1p120f};
      std::copy_n(special, 7, b.begin() + offset);
      std::copy_n(special, 7, a.begin() + offset + tokens * tokens);
    }
    for (std::size_t h = 0; h < heads; ++h)
      for (std::size_t t = 0; t < tokens; ++t)
        std::copy_n(b.data() + offset + (t * heads + h) * width, width,
                    packed.data() + offset + (h * tokens + t) * width);
    x.reset(a);
    w.reset(b);
    dense.reset(packed);
    result.reset(empty);
    reference.reset(empty);
    const auto lhs = left(offset), rhs = operand(offset);
    for (Buffer *source : {&x, direct ? &w : &dense}) {
      bool rejected = false;
      try {
        plan.run(ctx, {lhs, rhs, rows(*source, offset + 1)});
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "dV accepted overlapping output on rebind");
    }
    baseline.run(ctx, {matrix(offset, !transpose), rows(dense, offset), rows(reference, offset)});
    plan.run(ctx, {lhs, rhs, rows(result, offset)});
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    const auto got = result.read();
    require(!std::memcmp(got.data(), reference.read().data(), result.bytes()), "dV bits changed");
    require(!std::memcmp(x.read().data(), a.data(), x.bytes()) &&
                !std::memcmp(w.read().data(), b.data(), w.bytes()) &&
                !std::memcmp(dense.read().data(), packed.data(), dense.bytes()), "dV input changed");
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (i < std::size_t(offset) || i >= offset + count) {
        require(got[i] == -55.f, "dV guard changed");
      } else if (!trial) {
        const auto p = i - offset, h = p / width / tokens, t = p / width % tokens;
        const auto src = ((t + tokens - 1) % tokens * heads + h) * width + p % width;
        require(got[i] == b[offset + src], "wrong transposed dV index");
      }
    }
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "usage: hygon_gemm_dv ORDINAL PCI");
    const int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    char pci[64]{};
    checked(cudaDeviceGetPCIBusId(pci, sizeof(pci), ordinal));
    require(std::string(pci) == argv[2], "wrong device");
    Device device(Device::Type::kHygon, ordinal);
    for (bool transposed : {false, true}) {
      exercise(device, 16, 72, transposed);
      exercise(device, 8, 128, transposed);
    }
    std::cout << "HYGON_VISION_DV_PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
