#include <infini/ops/contracts/gemm.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BF = infini::rt::BFloat16;

struct Storage {
  BF *ptr = nullptr;
  explicit Storage(std::size_t count) {
    checked(cudaMalloc(reinterpret_cast<void **>(&ptr), (count + 2) * sizeof(BF)));
  }
  ~Storage() { cudaFree(ptr); }
  Storage(const Storage &) = delete;
  Storage &operator=(const Storage &) = delete;
};

enum class Layout { Row, Column, Transposed, Padded };

void exercise(Device device, std::size_t m, std::size_t k, Layout layout, float alpha) {
  const bool row = layout == Layout::Row;
  const bool transposed = layout == Layout::Transposed;
  const std::size_t pitch = k + (layout == Layout::Padded);
  std::vector<BF> a(m * k), b(8 * pitch), expected(m * 8);
  std::mt19937 gen(1729 + m);
  auto next = [&] {
    return BF::FromFloat(std::ldexp(float(int(gen() % 511) - 255), int(gen() % 23) - 18));
  };
  for (auto &v : a) v = next();
  for (auto &v : b) v = next();
  auto weight = [&](std::size_t t, std::size_t col) -> BF & {
    return b[row ? t * 8 + col : col * pitch + t];
  };

  std::fill_n(a.begin(), 5 * k, BF{0});
  // Alternating finite extrema must cancel in order. A different grouping
  // could overflow here. The next row intentionally overflows to infinity.
  a[k] = a[k + 2] = a[2 * k] = a[2 * k + 1] = BF{0x7f7f};
  a[k + 1] = a[k + 3] = BF{0xff7f};
  // A separately rounded product would give inf + (-inf) in row 3
  // and lose cancellation with a finite accumulator in row 4.
  a[3 * k + 4] = BF{0x7f7f};
  a[3 * k + 5] = BF{0xff7f};
  a[4 * k] = BF{0xff7f};
  a[4 * k + 4] = BF{0x7f7f};
  // The middle term must round away before the two large terms cancel.
  // Place the triple across a tile boundary and keep a nonzero last term.
  a[126] = BF::FromFloat(0x1p30f);
  a[127] = BF::FromFloat(1.f);
  a[128] = BF::FromFloat(-0x1p30f);
  a[k - 1] = BF::FromFloat(2.f);
  for (std::size_t col = 0; col < 8; ++col) {
    for (int t = 0; t < 4; ++t) weight(t, col) = BF::FromFloat(1.f);
    weight(4, col) = weight(5, col) = BF::FromFloat(2.f);
    weight(126, col) = weight(127, col) = weight(128, col) = BF::FromFloat(1.f);
    weight(k - 1, col) = BF::FromFloat(float(col + 1));
  }
  for (std::size_t r = 0; r < m; ++r)
    for (std::size_t c = 0; c < 8; ++c) {
      float sum = 0;
      for (std::size_t t = 0; t < k; ++t)
        sum = std::fma(a[r * k + t].ToFloat(), weight(t, c).ToFloat(), sum);
      expected[r * 8 + c] = BF::FromFloat(alpha * sum);
    }

  Storage x(a.size()), w(b.size()), y(expected.size());
  auto args = [&](int offset) {
    const auto stride = Tensor::Stride(pitch);
    const auto type = DataType::kBFloat16;
    return contracts::Gemm::Args{
        Tensor(x.ptr + offset, {m, k}, type, device),
        transposed ? Tensor(w.ptr + offset, {8, k}, type, device)
                   : Tensor(w.ptr + offset, {k, 8}, type, device,
                            {row ? 8 : 1, row ? 1 : stride}),
        Tensor(y.ptr + offset, {m, 8}, type, device)};
  };
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.handle;
  functional::GemmAttrs attrs;
  attrs.allow_reduced_precision_reduction = true;
  attrs.trans_b = transposed;
  attrs.alpha = alpha;
  const auto initial = args(0);
  auto plan = functional::prepare_gemm(ctx, initial.a, initial.b, initial.y, attrs);
  require(plan.provider_id() == "hygon_dtk.hygon.linear_algebra.gemm.strided" &&
              plan.workspace_size_in_bytes() == 0,
          "unexpected projection provider or workspace");
  for (int offset : {0, 1}) {
    ctx.stream = offset ? second.handle : first.handle;
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const auto live = args(offset);
    std::vector<BF> result(expected.size() + 2);
    checked(cudaMemcpyAsync(x.ptr + offset, a.data(), a.size() * sizeof(BF),
                            cudaMemcpyHostToDevice, stream));
    checked(cudaMemcpyAsync(w.ptr + offset, b.data(), b.size() * sizeof(BF),
                            cudaMemcpyHostToDevice, stream));
    checked(cudaMemsetAsync(y.ptr, 0xff, result.size() * sizeof(BF), stream));
    plan.run(ctx, live);
    checked(cudaMemcpyAsync(result.data(), y.ptr, result.size() * sizeof(BF),
                            cudaMemcpyDeviceToHost, stream));
    checked(cudaStreamSynchronize(stream));
    require(result.back().bits == 0xffff && result[offset ? 0 : expected.size()].bits == 0xffff,
            "projection wrote outside the output");
    require(std::memcmp(result.data() + offset, expected.data(), expected.size() * sizeof(BF)) == 0,
            "projection differs from ordered FP32 reference");
  }
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "usage: hygon_gemm_projection_4096 ORDINAL");
  const int ordinal = std::stoi(argv[1]);
  checked(cudaSetDevice(ordinal));
  const Device device(Device::Type::kHygon, ordinal);
  for (int m : {256, 315, 322, 327, 328, 330, 355, 357, 358, 512})
    for (auto layout : {Layout::Row, Layout::Column})
      exercise(device, m, 4096, layout, 1.f);
  exercise(device, 327, 4096, Layout::Transposed, -0.75f);
  exercise(device, 327, 4096, Layout::Padded, 1.f);
  exercise(device, 255, 4096, Layout::Column, 1.f);
  exercise(device, 315, 4095, Layout::Row, 1.f);
  exercise(device, 315, 4097, Layout::Column, 1.f);
  std::cout << "ordered BF16 projections passed\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
