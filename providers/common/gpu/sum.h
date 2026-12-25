#pragma once
#include "floating.h"
#include <infini/ops/contracts/sum.h>

namespace {
__global__ void compute(Floating x, Floating y, Size width, Size step, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size base = (i / step) * step * width + i % step;
    float sum = 0;
    for (Size j = 0; j < width; ++j) sum += x.read(base + j * step);
    y.write(i, sum);
  }
}

struct Native final : FloatingKernel<contracts::Sum> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!a.input.ndim() || !v.dim || v.dim->size() != 1 || a.input.size(v.dim->front()) > 16384)
      return Support::No("one bounded reduction axis required");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    const auto d = v.dim->front();
    const Size axis = d < 0 ? d + a.input.ndim() : d;
    Size step = 1;
    for (Size j = axis + 1; j < a.input.ndim(); ++j) step *= a.input.size(j);
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.out), a.input.size(axis), step, n);
    check_launch();
  }
};
} // namespace
