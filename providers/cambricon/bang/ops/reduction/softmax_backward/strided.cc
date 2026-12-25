#include "../../numeric.h"

struct BangSoftmaxBackward {
  BangArray dy, y, dx;
  int rows, width, inner;
};
void launch_bang_softmax_backward_strided(BangSoftmaxBackward, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangSoftmaxBackward a) {
  for (int i = taskId; i < a.rows; i += taskDim) {
    const int base = i / a.inner * a.width * a.inner + i % a.inner;
    float sum = 0.f;
    for (int j = 0; j < a.width; ++j) {
      const int p = base + j * a.inner;
      sum += load(a.dy, p) * load(a.y, p);
    }
    for (int j = 0; j < a.width; ++j) {
      const int p = base + j * a.inner;
      store(a.dx, p, load(a.y, p) * (load(a.dy, p) - sum));
    }
  }
}
} // namespace
void launch_bang_softmax_backward_strided(BangSoftmaxBackward a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/softmax_backward.h>
namespace {
struct Native final : Numeric<contracts::SoftmaxBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.output.dtype() == DataType::kFloat32) return Support::No("requires reduced precision");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.output.numel()) return;
    const int axis = v.dim < 0 ? int(a.output.ndim()) + v.dim : v.dim;
    const int width = a.output.size(axis);
    int inner = 1;
    for (int i = axis + 1; i < int(a.output.ndim()); ++i) inner *= a.output.size(i);
    launch_bang_softmax_backward_strided({array_of(a.grad_output), array_of(a.output), array_of(a.grad_input),
        int(a.output.numel()) / width, width, inner},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
