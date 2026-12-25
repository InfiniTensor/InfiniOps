#pragma once
#include "floating.h"
#include <infini/ops/contracts/layer_norm.h>

namespace {
__global__ void compute(Floating x, Floating weight, Floating bias, Floating out, float eps, Size width, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    float mean = 0, m2 = 0;
    for (Size j = 0; j < width; ++j) {
      const float value = x.read(i * width + j);
      const float delta = value - mean;
      mean += delta / float(j + 1);
      m2 += delta * (value - mean);
    }
    const float inv = 1.f / sqrtf(m2 / float(width) + eps);
    for (Size j = 0; j < width; ++j) {
      const Size pos = i * width + j;
      out.write(pos, ((x.read(pos) - mean) * inv) * weight.read(j, 1.f) + bias.read(j));
    }
  }
}

struct Native final : FloatingKernel<contracts::LayerNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!a.input.ndim() || a.input.size(-1) > 16384) return Support::No("bounded layer norm only");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.input.numel() ? a.input.numel() / a.input.size(-1) : 0;
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.weight), Floating(a.bias), Floating(a.out), float(v.eps), a.input.size(-1), n);
    check_launch();
  }
};
} // namespace
