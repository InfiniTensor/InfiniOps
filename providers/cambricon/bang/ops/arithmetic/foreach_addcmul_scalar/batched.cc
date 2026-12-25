#include "../../foreach.h"

void launch_bang_foreach_addcmul_scalar(BangList, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
struct Op {
  static __mlu_func__ float apply(float x, float y, float z, float alpha) {
    return alpha == 1.f ? fmaf(y, z, x) : fmaf(alpha, y * z, x);
  }
};
} // namespace
void launch_bang_foreach_addcmul_scalar(BangList list, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  list_kernel<Op, 2, true><<<grid, cnrtFuncTypeUnion1, queue>>>(list);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/foreach_addcmul_scalar.h>
namespace {
struct Native final : ListKernel<contracts::ForeachAddcmulScalar> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    submit(ctx, a, float(v.alpha), &a.other, &a.third, launch_bang_foreach_addcmul_scalar);
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
