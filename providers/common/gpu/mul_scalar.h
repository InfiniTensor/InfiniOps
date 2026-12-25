#pragma once
#include "floating.h"
#include <infini/ops/contracts/mul_scalar.h>

namespace {
__global__ void compute(Floating input, Floating out, float alpha, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    out.write(i, input.read(i) * alpha);
  }
}

struct Native final : FloatingKernel<contracts::MulScalar> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.out), float(v.alpha), n);
    check_launch();
  }
};
} // namespace
