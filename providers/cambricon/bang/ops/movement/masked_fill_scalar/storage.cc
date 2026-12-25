#include "../../real.h"

struct StorageMaskedFillScalar {
  BangArray input, mask, out;
  int count;
  bang_fp64::Bits value;
};
void launch_bang_masked_fill_scalar_storage(StorageMaskedFillScalar, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageMaskedFillScalar a) {
  using namespace bang_fp64;
  for (int i = taskId; i < a.count; i += taskDim)
    write(a.out, i, read(a.mask, i).lo ? scalar(a.value) : read(a.input, i));
}
} // namespace
void launch_bang_masked_fill_scalar_storage(StorageMaskedFillScalar a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/masked_fill_scalar.h>
namespace {
struct Native final : Numeric<contracts::MaskedFillScalar> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU MaskedFillScalar exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.input.dtype() == DataType::kFloat64;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_masked_fill_scalar_storage({
        array_of(a.input, &a.out), array_of(a.mask, &a.out), array_of(a.out),
        int(a.out.numel()), bits_of(v.value)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
