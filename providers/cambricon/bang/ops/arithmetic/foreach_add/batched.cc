#include "../../foreach.h"

void launch_bang_foreach_add(BangList, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
struct Op {
  static __mlu_func__ float apply(float x, float y, float, float alpha) {
    return fmaf(alpha, y, x);
  }
};
} // namespace
void launch_bang_foreach_add(BangList list, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  list_kernel<Op, 1, true><<<grid, cnrtFuncTypeUnion1, queue>>>(list);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/foreach_add.h>
namespace {
struct Native final : ListKernel<contracts::ForeachAdd> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    submit(ctx, a, float(v.alpha), &a.other, nullptr, launch_bang_foreach_add);
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
