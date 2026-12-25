#pragma once
#include "bitwise.h"
#include <infini/ops/contracts/bool_or.h>

namespace {
__global__ void compute(View x, View other, View out, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    out.at<bool>(i) = x.at<bool>(i) || other.at<bool>(i);
  }
}

struct Native final : BitwiseKernel<contracts::BoolOr> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.input), View(a.other), View(a.out), n);
    check_launch();
  }
};
} // namespace
