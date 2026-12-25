#pragma once
#include "floating.h"
#include <infini/ops/contracts/fused_qk_norm.h>

namespace {
__global__ void compute(Floating packed, Floating qw, Floating kw, Size q, Size active,
                        Size width, float eps, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size head = i % active;
    const Size base = (i / active) * packed.sizes[1] + head * width;
    float sum = 0;
    for (Size j = 0; j < width; ++j) {
      const float value = packed.read(base + j);
      sum += value * value;
    }
    const float inv = 1.f / sqrtf(sum / float(width) + eps);
    for (Size j = 0; j < width; ++j)
      packed.write(base + j, (packed.read(base + j) * inv) * (head < q ? qw.read(j) : kw.read(j)));
  }
}

struct Native final : FloatingKernel<contracts::FusedQkNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (v.head_dim > 16384) return Support::No("bounded RMS width only");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.qkv.size(0) * (v.num_heads_q + v.num_heads_k);
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.qkv), Floating(a.q_weight), Floating(a.k_weight), v.num_heads_q,
        v.num_heads_q + v.num_heads_k, v.head_dim, float(v.eps), n);
    check_launch();
  }
};
} // namespace
