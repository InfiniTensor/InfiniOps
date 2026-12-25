#pragma once
#include "floating.h"
#include <infini/ops/contracts/row_l2_normalize.h>

namespace {
__global__ void compute(Floating x, Floating out, float eps, Size width, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    float sum = 0;
    for (Size j = 0; j < width; ++j) {
      const float value = x.read(i * width + j);
      sum += value * value;
    }
    const float norm = out.rounded(sqrtf(sum)), floor = out.rounded(eps);
    const float den = norm < floor ? floor : norm;
    for (Size j = 0; j < width; ++j)
      out.write(i * width + j, x.read(i * width + j) / den);
  }
}

struct Native final : FloatingKernel<contracts::RowL2Normalize> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.input.size(1) > 16384) return Support::No("serial norm requires a bounded width");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.input.numel() ? a.input.size(0) : 0;
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.out), float(v.eps), a.input.size(1), n);
    check_launch();
  }
};
} // namespace
