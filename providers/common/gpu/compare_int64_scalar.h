#pragma once
#include "bitwise.h"
#include <infini/ops/contracts/compare_int64_scalar.h>

namespace {
__global__ void compute(View x, View out, std::int64_t threshold, bool less, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    out.at<bool>(i) = (x.at<std::int64_t>(i) < threshold) == less;
  }
}

struct Native final : BitwiseKernel<contracts::CompareInt64Scalar> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.input), View(a.out), v.threshold, v.less_than, n);
    check_launch();
  }
};
} // namespace
