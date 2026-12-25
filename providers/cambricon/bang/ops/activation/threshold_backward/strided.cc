#include "../../numeric.h"

struct BangThresholdBackward {
  BangArray x, y, out;
  int count;
  float value;
};
void launch_bang_threshold_backward_strided(BangThresholdBackward, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangThresholdBackward a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    store(a.out, i, load(a.y, i) <= a.value ? 0.f : load(a.x, i));
  }
}
} // namespace
void launch_bang_threshold_backward_strided(BangThresholdBackward a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/threshold_backward.h>
namespace {
struct Native final : Numeric<contracts::ThresholdBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.input.dtype() != DataType::kFloat16 && a.input.dtype() != DataType::kBFloat16)
      return Support::No("requires reduced-precision storage");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    launch_bang_threshold_backward_strided({array_of(a.input, &a.out), array_of(a.other, &a.out),
        array_of(a.out), int(a.out.numel()), float(v.threshold)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
