#include "../../words.h"

struct StorageMulScalar {
  BangArray input, out;
  int count;
  bang_fp64::Bits alpha;
};
void launch_bang_mul_scalar_storage(StorageMulScalar, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageMulScalar a) {
  using namespace bang_fp64;
  for (int i = taskId; i < a.count; i += taskDim)
    write(a.out, i, product(read(a.input, i), {a.alpha.lo, a.alpha.hi}));
}
} // namespace
void launch_bang_mul_scalar_storage(StorageMulScalar a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/mul_scalar.h>
namespace {
struct Native final : Numeric<contracts::MulScalar> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU MulScalar exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.input.dtype() == DataType::kFloat64;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_mul_scalar_storage({
        array_of(a.input), array_of(a.out), int(a.out.numel()), bits_of(v.alpha)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
