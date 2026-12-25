#pragma once
#include "floating.h"
#include <infini/ops/contracts/silu_and_mul_staged_sigmoid.h>

namespace {
// The v1 provider owns the saturating approximation. Seven is the first
// integer cutoff where the discarded logistic tail is below FP16 epsilon.
// Rescale the retained interval to [0, 1] for continuity and odd symmetry
// about 0.5. The v2 exponential contract deliberately has no such rescaling.
__device__ float saturated_sigmoid(float x) {
  if (x <= -7.f) return 0.f;
  if (x >= 7.f) return 1.f;
  const float tail = 1.f / (1.f + expf(7.f));
  return (1.f / (1.f + expf(-x)) - tail) / (1.f - 2.f * tail);
}

__global__ void compute(Floating x, Floating out, Size width, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size pos = (i / width) * (2 * width) + i % width;
    const float gate = x.read(pos);
    const float activated = out.rounded(gate * saturated_sigmoid(gate));
    out.write(i, activated * x.read(pos + width));
  }
}

struct Native final : FloatingKernel<contracts::SiluAndMulStagedSigmoid> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.out), a.out.size(-1), n);
    check_launch();
  }
};
} // namespace
