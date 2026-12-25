#include "../../foreach.h"

void launch_bang_foreach_sqrt(BangList, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
struct Op {
  static __mlu_func__ float apply(float, float y, float, float) {
    return sqrtf(y);
  }
};
} // namespace
void launch_bang_foreach_sqrt(BangList list, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  list_kernel<Op, 1, false><<<grid, cnrtFuncTypeUnion1, queue>>>(list);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/foreach_sqrt.h>
namespace {
struct Native final : ListKernel<contracts::ForeachSqrt> {
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    submit(ctx, a, 0.f, &a.other, nullptr, launch_bang_foreach_sqrt);
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
