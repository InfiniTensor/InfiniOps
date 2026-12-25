#pragma once
#include "floating.h"
#include <infini/ops/contracts/rms_norm_residual_fp32.h>

namespace {
__global__ void compute(Floating x, Floating residual, Floating weight, Floating post,
                        Floating out, Floating residual_out, float eps, Size width, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size base = i * width;
    float sum = 0.f;
    for (Size j = base; j < base + width; ++j) {
      float v = x.read(j) + residual.read(j);
      if (post.ptr) v += post.read(j);
      sum += v * v;
      residual_out.write(j, v);
    }
    // Recompute in FP32. The independently rounded residual_out may be FP16.
    const float inv = 1.f / sqrtf(sum / float(width) + eps);
    for (Size j = base; j < base + width; ++j) {
      float v = x.read(j) + residual.read(j);
      if (post.ptr) v += post.read(j);
      out.write(j, (v * inv) * weight.read(j - base));
    }
  }
}

struct Native final : FloatingKernel<contracts::RmsNormResidualFp32> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.input.size(1) > 16384)
      return Support::No("serial RMS reduction requires a bounded axis");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.input.size(0);
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.residual), Floating(a.weight), Floating(a.post_residual),
        Floating(a.out), Floating(a.residual_out), float(v.eps), a.input.size(1), n);
    check_launch();
  }
};
} // namespace
