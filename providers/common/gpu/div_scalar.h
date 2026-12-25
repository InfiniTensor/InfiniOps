#pragma once
#include "view.h"
#include <infini/ops/contracts/div_scalar.h>

namespace {
__global__ void compute(View x, View y, float divisor, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    y.at(i) = x.at(i) / divisor;
  }
}

struct Native final : Strided<contracts::DivScalar> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.input), View(a.out), float(v.divisor), n);
    check_launch();
  }
};
} // namespace
