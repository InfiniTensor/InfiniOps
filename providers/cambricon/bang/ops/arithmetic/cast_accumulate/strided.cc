#include "../../numeric.h"

struct BangCastAccumulate {
  BangArray input, out;
  int count;
};
void launch_bang_cast_accumulate_strided(BangCastAccumulate, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangCastAccumulate a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const float x = load(a.input, i);
    store(a.out, i, load(a.out, i) + x);
  }
}
} // namespace
void launch_bang_cast_accumulate_strided(BangCastAccumulate a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/cast_accumulate.h>
namespace {
struct Native final : Numeric<contracts::CastAccumulate> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    launch_bang_cast_accumulate_strided({array_of(a.input), array_of(a.out), int(a.out.numel())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
