#pragma once
#include "floating.h"
#include <infini/ops/contracts/addmm.h>

namespace {
__global__ void compute(Floating bias, Floating x, Floating w, Floating out, float alpha, float beta, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size cols = out.sizes[1], r = i / cols, c = i % cols, k = x.sizes[1];
    float value = 0.f;
    if (alpha != 0 && k) {
      for (Size j = 0; j < k; ++j)
        value += x.read(r * k + j) * w.read(j * cols + c);
      value *= alpha;
    }
    if (beta != 0) {
      const Size row = bias.rank == 2 && bias.sizes[0] != 1 ? r : 0;
      const Size width = bias.rank ? bias.sizes[bias.rank - 1] : 1;
      value += beta * bias.read(row * width + (width == 1 ? 0 : c));
    }
    out.write(i, value);
  }
}

struct Native final : FloatingKernel<contracts::Addmm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (v.alpha && a.input.size(1) && a.out.numel() > (1u << 24) / a.input.size(1))
      return Support::No("direct addmm is bounded to small products");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.bias), Floating(a.input), Floating(a.other), Floating(a.out), v.alpha, v.beta, n);
    check_launch();
  }
};
} // namespace
