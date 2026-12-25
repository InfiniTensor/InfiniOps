#include "../../route.h"

void launch_bang_topk_softmax_strided(BangRoute, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
void launch_bang_topk_softmax_strided(BangRoute a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  route<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/topk_softmax.h>
namespace {
struct Native final : Numeric<contracts::TopkSoftmax> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU TopkSoftmax exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.input.size(1) <= 1024;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_topk_softmax_strided({
        array_of(a.input), array_of(a.bias), array_of(a.padding),
        array_of(a.weights), array_of(a.indices), array_of(a.token_indices),
        {}, 0, v.softcap, v.min_sum, 1.f, false, v.renormalize},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
