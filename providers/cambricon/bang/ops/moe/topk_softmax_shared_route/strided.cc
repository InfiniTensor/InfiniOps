#include "../../route.h"

void launch_bang_topk_softmax_shared_route_strided(BangRoute, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
void launch_bang_topk_softmax_shared_route_strided(BangRoute a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  route<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/topk_softmax_shared_route.h>
namespace {
struct Native final : Numeric<contracts::TopkSoftmaxSharedRoute> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU TopkSoftmaxSharedRoute exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.gating_output.size(1) <= 1024 && v.shared_expert <= INT32_MAX && !a.bias;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_topk_softmax_shared_route_strided({
        array_of(a.gating_output), array_of(a.bias), array_of(a.is_padding),
        array_of(a.topk_weights), array_of(a.topk_indices), array_of(a.token_expert_indices),
        array_of(a.shared_logits), int(v.shared_expert), v.softcap, v.min_sum, 1.f, false, v.renormalize},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
