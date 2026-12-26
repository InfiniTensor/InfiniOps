#include "../../numeric.h"

struct BangCast {
  BangArray input, out;
  int count;
};
void launch_bang_cast_strided(BangCast, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangCast a) {
  for (int i = taskId; i < a.count; i += taskDim)
    store(a.out, i, load(a.input, i));
}
} // namespace
void launch_bang_cast_strided(BangCast a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/cast.h>
namespace {
struct Native final : Numeric<contracts::Cast> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.input.dtype() == a.out.dtype()) return Support::No("mixed floating cast only");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    launch_bang_cast_strided({array_of(a.input), array_of(a.out), int(a.out.numel())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
