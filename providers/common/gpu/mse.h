#pragma once
#include "floating.h"
#include <infini/ops/contracts/mse.h>

namespace {
__global__ void compute(Floating x, Floating target, Floating grad, Floating out, int reduction, bool backward, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    if (backward || reduction == 0) {
      const float diff = x.read(i) - target.read(i);
      const float factor = reduction == 1 ? 2.f / float(x.count) : 2.f;
      out.write(i, backward ? factor * diff * grad.read(reduction ? 0 : i) : diff * diff);
    } else {
      float sum = 0.f;
      for (Size j = 0; j < x.count; ++j) {
        const float diff = x.read(j) - target.read(j);
        sum += diff * diff;
      }
      out.write(i, reduction == 1 ? sum / float(x.count) : sum);
    }
  }
}

struct Native final : FloatingKernel<contracts::Mse> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (v.reduction && !a.grad && a.input.numel() > 16384)
      return Support::No("serial MSE reduction requires a short input");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.target), Floating(a.grad), Floating(a.out), int(v.reduction), bool(a.grad), n);
    check_launch();
  }
};
} // namespace
