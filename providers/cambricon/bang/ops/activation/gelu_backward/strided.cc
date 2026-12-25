#include "../../numeric.h"

struct BangGeluBackward {
  BangArray x, y, out;
  int count;
  bool approx;
};
void launch_bang_gelu_backward_strided(BangGeluBackward, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangGeluBackward a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const float x = load(a.x, i);
    float derivative;
    if (a.approx) {
      const float k = 0.7978845608028654f, c = 0.044715f;
      const float t = tanhf(k * (x + c * x * x * x));
      derivative = 0.5f * (1.f + t);
      if (t > -1.f && t < 1.f)
        derivative += 0.5f * x * (1.f - t * t) * k * (1.f + 3.f * c * x * x);
    } else {
      derivative = 0.5f * (1.f + erff(x * 0.7071067811865475f)) +
                   x * 0.3989422804014327f * expf(-0.5f * x * x);
    }
    store(a.out, i, load(a.y, i) * derivative);
  }
}
} // namespace
void launch_bang_gelu_backward_strided(BangGeluBackward a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/gelu_backward.h>
namespace {
struct Native final : Numeric<contracts::GeluBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.input.dtype() != DataType::kFloat16 && a.input.dtype() != DataType::kBFloat16)
      return Support::No("requires reduced-precision storage");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.grad_input.numel()) return;
    launch_bang_gelu_backward_strided({array_of(a.input, &a.grad_input), array_of(a.grad_output, &a.grad_input),
        array_of(a.grad_input), int(a.grad_input.numel()), v.tanh_approximation},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
