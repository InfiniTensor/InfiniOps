#pragma once
#include "floating.h"
#include <infini/ops/contracts/rms_norm_gate_mul.h>

namespace {
__global__ void compute(Floating x, Floating weight, Floating gate, Floating out,
                        Size width, float eps, bool sigmoid, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size base = i * width;
    float sum = 0;
    for (Size j = base; j < base + width; ++j) {
      const float value = x.read(j);
      sum += value * value;
    }
    const float inv = 1.f / sqrtf(sum / float(width) + eps);
    for (Size j = 0; j < width; ++j) {
      const float value = gate.read(base + j);
      const float activation = (sigmoid ? 1.f : value) / (1.f + expf(-value));
      const float normalized = x.rounded((x.read(base + j) * inv) * weight.read(j));
      out.write(base + j, normalized * gate.rounded(activation));
    }
  }
}

struct Native final : FloatingKernel<contracts::RmsNormGateMul> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!a.input.size(1) || a.input.size(1) > 16384) return Support::No("bounded RMS width only");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.input.size(0);
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.weight), Floating(a.gate), Floating(a.out),
        a.input.size(1), float(v.eps), v.sigmoid_gate, n);
    check_launch();
  }
};
} // namespace
