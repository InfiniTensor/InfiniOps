#include "../../numeric.h"

struct BangMulScalar {
  BangArray input, out;
  int count;
  float alpha;
};
void launch_bang_mul_scalar_strided(BangMulScalar, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangMulScalar a) {
  for (int i = taskId; i < a.count; i += taskDim)
    store(a.out, i, load(a.input, i) * a.alpha);
}
} // namespace
void launch_bang_mul_scalar_strided(BangMulScalar a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/mul_scalar.h>
namespace {
struct Native final : Numeric<contracts::MulScalar> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    launch_bang_mul_scalar_strided({array_of(a.input), array_of(a.out), int(a.out.numel()),
        float(v.alpha)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
