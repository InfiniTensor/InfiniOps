#include "../../foreach.h"

void launch_bang_foreach_lerp_scalar(BangList, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
struct Op {
  static __mlu_func__ float apply(float x, float y, float, float alpha) {
    const float delta = y - x;
    return fabsf(alpha) < 0.5f ? x + alpha * delta
                    : y - (1.f - alpha) * delta;
  }
};
} // namespace
void launch_bang_foreach_lerp_scalar(BangList list, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  list_kernel<Op, 1, true><<<grid, cnrtFuncTypeUnion1, queue>>>(list);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/foreach_lerp_scalar.h>
namespace {
struct Native final : ListKernel<contracts::ForeachLerpScalar> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    submit(ctx, a, float(v.alpha), &a.other, nullptr, launch_bang_foreach_lerp_scalar);
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
