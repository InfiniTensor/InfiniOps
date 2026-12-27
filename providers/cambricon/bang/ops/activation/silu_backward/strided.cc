#include "cropped.h"

void launch_bang_silu_backward_strided(BangSiluBackward, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangSiluBackward a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const float x = load(a.x, i);
    const float sigmoid = 1.f / (1.f + expf(-x));
    store(a.out, i, load(a.y, i) * sigmoid * (1.f + x * (1.f - sigmoid)));
  }
}
} // namespace
void launch_bang_silu_backward_strided(BangSiluBackward a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  const auto &x = a.x;
  const auto &dy = a.y;
  if (x.type == kBangBF16 && x.rank == 3 && x.shape[0] == 1 && x.shape[1] >= 32 &&
      x.shape[2] >= 64 && x.shape[2] <= 1024 && x.stride[2] == 1 &&
      x.stride[1] > x.shape[2] && a.out.stride[2] == 1 && a.out.stride[1] == x.shape[2] &&
      ((dy.stride[2] == 1 && dy.stride[1] >= x.shape[2]) ||
       (dy.stride[1] == 1 && dy.stride[2] >= x.shape[1]))) {
    launch_cropped<false>(a, queue);
    return;
  }
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/silu_backward.h>
namespace {
struct Native final : Numeric<contracts::SiluBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.input.dtype() != DataType::kFloat16 && a.input.dtype() != DataType::kBFloat16)
      return Support::No("requires reduced-precision storage");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.grad_input.numel()) return;
    launch_bang_silu_backward_strided({array_of(a.input, &a.grad_input), array_of(a.grad_output, &a.grad_input),
        array_of(a.grad_input), int(a.grad_input.numel())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
