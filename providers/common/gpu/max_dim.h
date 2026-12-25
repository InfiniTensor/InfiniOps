#pragma once
#include "floating.h"
#include <infini/ops/contracts/max_dim.h>

namespace {
__global__ void compute(Floating x, Floating values, View indices, Size width, Size inner, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size base = (i / inner) * width * inner + i % inner;
    Size best = 0;
    float value = x.read(base);
    for (Size j = 1; j < width && value == value; ++j) {
      const float y = x.read(base + j * inner);
      if (y != y || y > value) {
        value = y;
        best = j;
      }
    }
    values.write(i, value);
    indices.at<int64_t>(i) = best;
  }
}

struct Native final : FloatingKernel<contracts::MaxDim> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!a.input.ndim()) return Support::No("requires ranked input");
    return domain(ctx, a, &a.indices);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.values.numel();
    if (!n) return;
    const Size axis = v.dim < 0 ? a.input.ndim() + v.dim : v.dim;
    Size inner = 1;
    for (Size j = axis + 1; j < a.input.ndim(); ++j) inner *= a.input.size(j);
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.values), View(a.indices), a.input.size(axis), inner, n);
    check_launch();
  }
};
} // namespace
