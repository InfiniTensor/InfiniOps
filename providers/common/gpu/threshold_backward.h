#pragma once
#include "floating.h"
#include <infini/ops/contracts/threshold_backward.h>

namespace {
__global__ void compute(Floating grad, Floating input, Floating out, double threshold, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    out.write(i, double(input.read(i)) <= threshold ? 0.f : grad.read(i));
  }
}

struct Native final : FloatingKernel<contracts::ThresholdBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.other), Floating(a.out), v.threshold, n);
    check_launch();
  }
};
} // namespace
