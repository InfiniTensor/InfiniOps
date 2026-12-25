#include "../../numeric.h"

struct BangFusedQkNorm {
  BangArray input, qw, kw;
  int rows, q, k, heads, width;
  float eps;
};
void launch_bang_fused_qk_norm_strided(BangFusedQkNorm, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangFusedQkNorm a) {
  for (int i = taskId; i < a.rows; i += taskDim) {
    const int head = i % (a.q + a.k);
    const int base = (i / (a.q + a.k) * a.heads + head) * a.width;
    float sum = 0.f;
    for (int d = 0; d < a.width; ++d) {
      const float x = load(a.input, base + d);
      sum += x * x;
    }
    const float inv = 1.f / sqrtf(sum / a.width + a.eps);
    for (int d = 0; d < a.width; ++d) {
      const float w = head < a.q ? load(a.qw, d) : load(a.kw, d);
      store(a.input, base + d, load(a.input, base + d) * inv * w);
    }
  }
}
} // namespace
void launch_bang_fused_qk_norm_strided(BangFusedQkNorm a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/fused_qk_norm.h>
namespace {
struct Native final : Numeric<contracts::FusedQkNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.qkv.numel()) return;
    launch_bang_fused_qk_norm_strided({array_of(a.qkv), array_of(a.q_weight), array_of(a.k_weight),
        int(a.qkv.size(0) * (v.num_heads_q + v.num_heads_k)), int(v.num_heads_q),
        int(v.num_heads_k), int(v.num_heads_q + v.num_heads_k + v.num_heads_v),
        int(v.head_dim), float(v.eps)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
