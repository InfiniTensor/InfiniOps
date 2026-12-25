#pragma once
#include "floating.h"
#include <infini/ops/contracts/projected_sigmoid_mix.h>

namespace {
__global__ void compute(Floating down, Floating weight, Floating normed,
                        Floating logits, Floating mixed, Floating inject, Size width, Size groups, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    if (i < mixed.count) {
      const Size row = i / width, col = i % width;
      float sum = 0;
      for (Size g = 0; g < groups; ++g) {
        const Size pos = (row * groups + g) * width + col;
        const Size k = down.sizes[down.rank - 1];
        float x = 0;
        for (Size j = 0; j < k; ++j) {
          const float z = down.read(row * k + j);
          const float act = down.rounded(z / (1.f + expf(-z)));
          x += act * weight.read((g * width + col) * k + j);
        }
        const float gate = normed.rounded(1.f / (1.f + expf(-x)));
        sum += gate * normed.read(pos);
      }
      mixed.write(i, sum / float(groups));
    }
    if (i < inject.count) inject.write(i, 2.f / (1.f + expf(-logits.read(i))));
  }
}

struct Native final : FloatingKernel<contracts::ProjectedSigmoidMix> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = std::max(a.mixed_out.numel(), a.inject_out.numel());
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.down), Floating(a.weight), Floating(a.normed), Floating(a.inject_logits),
        Floating(a.mixed_out), Floating(a.inject_out), v.hidden_size, v.groups, n);
    check_launch();
  }
};
} // namespace
