#include "../../inference.h"

struct BangCloverMaskRoutes {
  BangArray ids, live, out;
  int n, width;
  unsigned lo, hi;
};
void launch_bang_clover_mask_routes_strided(BangCloverMaskRoutes, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangCloverMaskRoutes a) {
  for (int i = taskId; i < a.n; i += taskDim) {
    if (flag(a.live, i/a.width)) copy_id(a.out, i, a.ids, i);
    else if (a.out.type == kBangI64) {
      auto *dst = static_cast<unsigned *>(a.out.data) + 2*physical(a.out, i);
      dst[0] = a.lo;
      dst[1] = a.hi;
    } else write_id(a.out, i, int(a.lo));
  }
}
} // namespace
void launch_bang_clover_mask_routes_strided(BangCloverMaskRoutes a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/clover_mask_routes.h>
namespace {
struct Native final : Numeric<contracts::CloverMaskRoutes> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU CloverMaskRoutes exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && (a.out.dtype() == DataType::kInt64 || v.num_experts <= INT32_MAX);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_clover_mask_routes_strided({
        array_of(a.ids), array_of(a.live), array_of(a.out),
        int(a.ids.numel()), int(a.ids.size(1)), unsigned(v.num_experts),
        unsigned(std::uint64_t(v.num_experts) >> 32)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
