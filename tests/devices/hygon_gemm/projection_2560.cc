#include <infini/ops/contracts/gemm.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BF16 = infini::rt::BFloat16;

auto allocate(std::size_t count) {
  void *p = nullptr;
  checked(cudaMalloc(&p, count * sizeof(BF16)));
  return std::unique_ptr<void, decltype(&cudaFree)>(p, cudaFree);
}

void exercise(const Context &ctx, std::size_t rows, std::size_t k, bool columns, bool trans_b) {
  constexpr std::size_t n = 8;
  std::vector<BF16> a(rows * k), b(k * n);
  std::vector<BF16> expected(rows * n + 2, BF16::FromFloat(-17.f)), got(expected);
  const auto weight = [&](std::size_t t, std::size_t j) -> BF16 & {
    return b[columns ? j * k + t : t * n + j];
  };
  for (std::size_t j = 0; j < n; ++j)
    for (std::size_t t = 0; t < k; ++t)
      weight(t, j) = BF16::FromFloat(t == 1 ? 2.f : t == k - 1 ? float(j + 1) : 1.f);

  // The first row distinguishes a fused multiply-add from overflow of a
  // standalone product. In the other rows unit increments at 2^24 vanish
  // before cancellation. Moving them to a separate partial sum changes y.
  const float large = std::ldexp(255.f, 120);
  for (std::size_t i = 0; i < rows; ++i) {
    auto *row = a.data() + i * k;
    std::fill_n(row, k, BF16::FromFloat(i ? 1.f : 0.f));
    row[0] = BF16::FromFloat(i ? 16777216.f : large);
    row[1] = BF16::FromFloat(i ? 0.f : -large);
    if (i) {
      row[k - 2] = BF16::FromFloat(-16777216.f);
      row[k - 1] = BF16::FromFloat(float(i % 23 + 1));
    }
    for (std::size_t j = 0; j < n; ++j)
      expected[1 + i * n + j] = BF16::FromFloat(i ? float((i % 23 + 1) * (j + 1)) : -large);
  }

  auto x = allocate(a.size()), w = allocate(b.size()), y = allocate(got.size());
  auto stream = static_cast<cudaStream_t>(ctx.stream);
  checked(cudaMemcpyAsync(x.get(), a.data(), a.size() * sizeof(BF16), cudaMemcpyHostToDevice, stream));
  checked(cudaMemcpyAsync(w.get(), b.data(), b.size() * sizeof(BF16), cudaMemcpyHostToDevice, stream));
  const auto bytes = got.size() * sizeof(BF16);
  checked(cudaMemcpyAsync(y.get(), got.data(), bytes, cudaMemcpyHostToDevice, stream));
  checked(cudaMemsetAsync(static_cast<BF16 *>(y.get()) + 1, 0xff, rows * n * sizeof(BF16), stream));

  const auto dtype = DataType::kBFloat16;
  const Tensor left(x.get(), {rows, k}, dtype, ctx.device);
  Tensor::Strides strides = columns ? Tensor::Strides{1, Tensor::Stride(k)} : Tensor::Strides{8, 1};
  if (trans_b) std::swap(strides[0], strides[1]);
  const Tensor right(w.get(), {trans_b ? n : k, trans_b ? k : n}, dtype, ctx.device, strides);
  const Tensor out(static_cast<BF16 *>(y.get()) + 1, {rows, n}, dtype, ctx.device);
  functional::GemmAttrs attrs;
  attrs.allow_reduced_precision_reduction = true;
  attrs.trans_b = trans_b;
  auto plan = functional::prepare_gemm(ctx, left, right, out, attrs);
  require(plan.provider_id() == "hygon_dtk.hygon.linear_algebra.gemm.strided", "unexpected GEMM provider");
  plan.run(ctx, {left, right, out});
  checked(cudaMemcpyAsync(got.data(), y.get(), bytes, cudaMemcpyDeviceToHost, stream));
  checked(cudaStreamSynchronize(stream));
  require(std::memcmp(got.data(), expected.data(), bytes) == 0, "ordered BF16 projection or guard mismatch");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_gemm_projection_2560 ORDINAL");
    const auto ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    Stream stream;
    Context ctx(Device(Device::Type::kHygon, ordinal));
    ctx.stream = stream.handle;
    for (bool columns : {false, true}) {
      for (auto rows : {255, 256, 316, 330, 362, 327, 384, 385})
        exercise(ctx, rows, 2560, columns, false);
      for (auto k : {2559, 2560, 2561})
        exercise(ctx, 327, k, columns, true);
    }
    std::cout << "checked ordered BF16 projections and fallback shapes\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
