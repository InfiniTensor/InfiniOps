#pragma once
#include "floating.h"
#include <infini/ops/contracts/fused_qk_rms_norm.h>

namespace {
__global__ void compute(Floating q, Floating kv, Floating qw, Floating kw, Floating qo, Floating ko,
                        Size qrows, float eps, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const bool query = i < qrows;
    const Floating &x = query ? q : kv, &w = query ? qw : kw, &y = query ? qo : ko;
    const Size width = x.sizes[2], base = (query ? i : i - qrows) * width;
    float sum = 0;
    for (Size j = 0; j < width; ++j) {
      const float v = x.read(base + j);
      sum += v * v;
    }
    const float inv = 1.f / sqrtf(sum / float(width) + eps);
    for (Size j = 0; j < width; ++j)
      y.write(base + j, (x.read(base + j) * inv) * w.read(j));
  }
}

struct Native final : FloatingKernel<contracts::FusedQkRmsNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.q.size(2) > 16384 || a.kv.size(2) > 16384) return Support::No("bounded RMS widths only");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.q.size(0) * (a.q.size(1) + a.kv.size(1));
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.q), Floating(a.kv), Floating(a.q_weight), Floating(a.kv_weight),
        Floating(a.q_output), Floating(a.kv_output), a.q.size(0) * a.q.size(1), float(v.eps), n);
    check_launch();
  }
};
} // namespace
