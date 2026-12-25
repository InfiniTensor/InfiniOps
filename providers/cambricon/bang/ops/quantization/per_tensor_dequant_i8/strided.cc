#include "../../numeric.h"

struct BangPerTensorDequantI8 {
  BangArray x, packed, scale;
  int count;
};
void launch_bang_per_tensor_dequant_i8_strided(BangPerTensorDequantI8, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangPerTensorDequantI8 a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int code = static_cast<const signed char *>(a.packed.data)[physical(a.packed, i)];
    store(a.x, i, float(code) * load(a.scale, 0));
  }
}
} // namespace
void launch_bang_per_tensor_dequant_i8_strided(BangPerTensorDequantI8 a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/per_tensor_dequant_i8.h>
namespace {
struct Native final : Numeric<contracts::PerTensorDequantI8> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.x.numel()) return;
    launch_bang_per_tensor_dequant_i8_strided({array_of(a.x), array_of(a.packed), array_of(a.scale), int(a.x.numel())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
