#pragma once
#include "floating.h"
#include <infini/ops/contracts/hc_combine_weighted_rms_norm.h>

namespace {
__global__ void compute(Floating hyper, Floating block, Floating injection, Floating weight,
                        Floating combined, Floating normed, Size width, Size groups, float eps, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size row = i / groups, channel = i % groups;
    const float gate = injection.read(i);
    float sum = 0;
    for (Size j = 0; j < width; ++j) {
      const Size pos = i * width + j;
      const float delta = combined.rounded(block.read(row * width + j) * gate);
      const float value = combined.rounded(hyper.read(pos) + delta);
      combined.write(pos, value);
      sum += value * value;
    }
    const float inv = 1.f / sqrtf(sum / float(width) + eps);
    for (Size j = 0; j < width; ++j) {
      const Size pos = i * width + j;
      normed.write(pos, combined.read(pos) * inv * weight.read(channel * width + j));
    }
  }
}

struct Native final : FloatingKernel<contracts::HcCombineWeightedRmsNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.injection_weight.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.hyper_input), Floating(a.block_output), Floating(a.injection_weight),
        Floating(a.weight), Floating(a.combined), Floating(a.normed), v.hidden_size, v.hc_count, v.eps, n);
    check_launch();
  }
};
} // namespace
