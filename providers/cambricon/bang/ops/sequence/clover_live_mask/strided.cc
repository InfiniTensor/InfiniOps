#include "../../inference.h"

struct BangCloverLiveMask {
  BangArray ids, previous, live;
  int n, lo, hi;
  bool refresh;
};
void launch_bang_clover_live_mask_strided(BangCloverLiveMask, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_func__ bool masked(const BangArray &v, int i, int lo, int hi) {
  if (v.type == kBangI32) return hi == (lo < 0 ? -1 : 0) && integer(v, i) == lo;
  const int *p = static_cast<const int *>(v.data) + 2*i;
  return p[0] == lo && p[1] == hi;
}
__mlu_global__ void compute(BangCloverLiveMask a) {
  for (int i = taskId; i < a.n; i += taskDim) {
    const bool live = a.refresh || masked(a.ids, i, a.lo, a.hi) || masked(a.previous, i, a.lo, a.hi);
    static_cast<signed char *>(a.live.data)[i] = live;
    copy_id(a.previous, i, a.ids, i);
  }
}
} // namespace
void launch_bang_clover_live_mask_strided(BangCloverLiveMask a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/clover_live_mask.h>
namespace {
struct Native final : Numeric<contracts::CloverLiveMask> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU CloverLiveMask exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false).supported;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_clover_live_mask_strided({
        array_of(a.ids), array_of(a.previous), array_of(a.live),
        int(a.ids.numel()), int(std::uint32_t(v.mask_id)),
        int(std::uint64_t(v.mask_id) >> 32), v.refresh},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
