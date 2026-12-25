#include "../../numeric.h"

struct BangFusedQkRmsNorm {
  BangArray q, kv, qw, kw, qout, kvout;
  int qr, kr, qd, kd;
  float eps;
};
void launch_bang_fused_qk_rms_norm_strided(BangFusedQkRmsNorm, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangFusedQkRmsNorm a) {
  for (int i = taskId; i < a.qr + a.kr; i += taskDim) {
    const bool query = i < a.qr;
    const auto &input = query ? a.q : a.kv;
    const auto &weight = query ? a.qw : a.kw;
    const auto &out = query ? a.qout : a.kvout;
    const int width = query ? a.qd : a.kd;
    const int base = (query ? i : i - a.qr) * width;
    float sum = 0.f;
    for (int d = 0; d < width; ++d) {
      const float x = load(input, base + d);
      sum += x * x;
    }
    const float inv = 1.f / sqrtf(sum / width + a.eps);
    for (int d = 0; d < width; ++d)
      store(out, base + d, load(input, base + d) * inv * load(weight, d));
  }
}
} // namespace
void launch_bang_fused_qk_rms_norm_strided(BangFusedQkRmsNorm a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/fused_qk_rms_norm.h>
namespace {
struct Native final : Numeric<contracts::FusedQkRmsNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!a.q.size(-1) || !a.kv.size(-1)) return Support::No("requires positive head widths");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_fused_qk_rms_norm_strided({array_of(a.q), array_of(a.kv), array_of(a.q_weight), array_of(a.kv_weight),
        array_of(a.q_output), array_of(a.kv_output), int(a.q.numel() / a.q.size(-1)),
        int(a.kv.numel() / a.kv.size(-1)), int(a.q.size(-1)), int(a.kv.size(-1)), v.eps},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
