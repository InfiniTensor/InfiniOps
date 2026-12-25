#pragma once
#include "floating.h"
#include <infini/ops/contracts/quick_gelu.h>

namespace {
__global__ void compute(Floating x, Floating out, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const float value = x.read(i);
    out.write(i, value / (1.f + expf(-1.702f * value)));
  }
}

struct Native final : FloatingKernel<contracts::QuickGelu> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.out), n);
    check_launch();
  }
};
} // namespace
