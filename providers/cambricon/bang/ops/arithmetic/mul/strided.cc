#include "../../numeric.h"

struct BangMul {
  BangArray x, y, out;
  int count;
};
void launch_bang_mul_strided(BangMul, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangMul a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    store(a.out, i, load(a.x, i) * load(a.y, i));
  }
}
} // namespace
void launch_bang_mul_strided(BangMul a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/mul.h>
namespace {
struct Native final : Numeric<contracts::Mul> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.input.dtype() != DataType::kFloat16 && a.input.dtype() != DataType::kBFloat16)
      return Support::No("requires reduced-precision storage");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    launch_bang_mul_strided({array_of(a.input, &a.out), array_of(a.other, &a.out),
        array_of(a.out), int(a.out.numel())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
