#pragma once
#include "floating.h"
#include <infini/ops/contracts/fused_add_rms_norm.h>

namespace {
__global__ void compute(Floating x, Floating residual, Floating weight, Size width, float eps, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size base = i * width;
    float sum = 0;
    for (Size j = base; j < base + width; ++j) {
      const float value = residual.rounded(x.read(j) + residual.read(j));
      residual.write(j, value);
      sum += value * value;
    }
    const float inv = 1.f / sqrtf(sum / float(width) + eps);
    for (Size j = 0; j < width; ++j)
      x.write(base + j, (residual.read(base + j) * inv) * weight.read(j, 1.f));
  }
}

struct Native final : FloatingKernel<contracts::FusedAddRmsNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!a.input.size(-1) || a.input.size(-1) > 16384) return Support::No("bounded RMS width only");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.input.numel() / a.input.size(-1);
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.residual), Floating(a.weight), a.input.size(-1), float(v.epsilon), n);
    check_launch();
  }
};
} // namespace
