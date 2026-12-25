#include "../../foreach.h"

void launch_bang_foreach_div_scalar(BangList, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
struct Op {
  static __mlu_func__ float apply(float x, float, float, float alpha) {
    return x / alpha;
  }
};
} // namespace
void launch_bang_foreach_div_scalar(BangList list, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  list_kernel<Op, 0, true><<<grid, cnrtFuncTypeUnion1, queue>>>(list);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/foreach_div_scalar.h>
namespace {
struct Native final : ListKernel<contracts::ForeachDivScalar> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    submit(ctx, a, float(v.alpha), nullptr, nullptr, launch_bang_foreach_div_scalar);
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
