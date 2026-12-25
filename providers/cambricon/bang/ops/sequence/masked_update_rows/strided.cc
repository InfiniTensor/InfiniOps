#include "../../inference.h"

struct BangMaskedUpdateRows {
  BangArray fresh, mask, cache, out;
  int n, width;
};
void launch_bang_masked_update_rows_strided(BangMaskedUpdateRows, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangMaskedUpdateRows a) {
  for (int i = taskId; i < a.n; i += taskDim) {
    const bool live = flag(a.mask, i/a.width);
    const float x = live ? load(a.fresh, i) : load(a.cache, i);
    if (live) store(a.cache, i, x);
    store(a.out, i, x);
  }
}
} // namespace
void launch_bang_masked_update_rows_strided(BangMaskedUpdateRows a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/masked_update_rows.h>
namespace {
struct Native final : Numeric<contracts::MaskedUpdateRows> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU MaskedUpdateRows exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false).supported;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    launch_bang_masked_update_rows_strided({
        array_of(a.fresh), array_of(a.mask), array_of(a.cache),
        array_of(a.out), int(a.out.numel()), int(a.out.numel() / a.mask.numel())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
