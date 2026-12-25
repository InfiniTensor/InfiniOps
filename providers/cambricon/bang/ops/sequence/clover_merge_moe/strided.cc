#include "../../inference.h"

struct BangCloverMergeMoe {
  BangArray fresh, live, cache, out;
  int n, width;
};
void launch_bang_clover_merge_moe_strided(BangCloverMergeMoe, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangCloverMergeMoe a) {
  for (int i = taskId; i < a.n; i += taskDim) {
    const bool live = flag(a.live, i/a.width);
    const float x = live ? load(a.fresh, i) : load(a.cache, i);
    if (live) store(a.cache, i, x);
    store(a.out, i, x);
  }
}
} // namespace
void launch_bang_clover_merge_moe_strided(BangCloverMergeMoe a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/clover_merge_moe.h>
namespace {
struct Native final : Numeric<contracts::CloverMergeMoe> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU CloverMergeMoe exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false).supported;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    launch_bang_clover_merge_moe_strided({
        array_of(a.fresh), array_of(a.live), array_of(a.cache),
        array_of(a.out), int(a.out.numel()), int(a.out.numel() / a.live.numel())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
