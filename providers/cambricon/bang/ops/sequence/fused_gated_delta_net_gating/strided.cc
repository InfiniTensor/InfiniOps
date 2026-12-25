#include "../../numeric.h"

struct BangFusedGatedDeltaNetGating {
  BangArray a_log, x, y, bias, g, beta_out;
  int count, heads;
  float beta, threshold;
};
void launch_bang_fused_gated_delta_net_gating_strided(BangFusedGatedDeltaNetGating, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangFusedGatedDeltaNetGating a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int h = i % a.heads;
    const float z = load(a.x, i) + load(a.bias, h);
    const float u = a.beta * z;
    const float sp = u > a.threshold ? z : log1pf(expf(u)) / a.beta;
    store(a.g, i, -expf(load(a.a_log, h)) * sp);
    store(a.beta_out, i, 1.f / (1.f + expf(-load(a.y, i))));
  }
}
} // namespace
void launch_bang_fused_gated_delta_net_gating_strided(BangFusedGatedDeltaNetGating a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/fused_gated_delta_net_gating.h>
namespace {
struct Native final : Numeric<contracts::FusedGatedDeltaNetGating> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.a.numel()) return;
    launch_bang_fused_gated_delta_net_gating_strided({array_of(a.a_log), array_of(a.a), array_of(a.b), array_of(a.dt_bias),
        array_of(a.g), array_of(a.beta_output), int(a.a.numel()), int(a.a.size(-1)),
        float(v.beta), float(v.threshold)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
