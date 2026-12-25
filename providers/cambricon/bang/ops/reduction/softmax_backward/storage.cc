#include "../../real.h"

struct StorageSoftmaxBackward {
  BangArray grad_output, output, grad_input;
  int rows, axis, inner;
};
void launch_bang_softmax_backward_storage(StorageSoftmaxBackward, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageSoftmaxBackward a) {
  using namespace bang_fp64;
  for (int i = taskId; i < a.rows; i += taskDim) {
    const int base = (i / a.inner) * a.axis * a.inner + i % a.inner;
    Word dot{};
    for (int j = 0; j < a.axis; ++j) {
      const int k = base + j*a.inner;
      dot = sum(dot, product(read(a.output, k), read(a.grad_output, k)));
    }
    for (int j = 0; j < a.axis; ++j) {
      const int k = base + j*a.inner;
      write(a.grad_input, k, product(read(a.output, k), sum(read(a.grad_output, k), negate(dot))));
    }
  }
}
} // namespace
void launch_bang_softmax_backward_storage(StorageSoftmaxBackward a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/softmax_backward.h>
namespace {
struct Native final : Numeric<contracts::SoftmaxBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU SoftmaxBackward exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.output.dtype() == DataType::kFloat64;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.output.numel()) return;
    const int dim = v.dim < 0 ? int(a.output.ndim()) + v.dim : v.dim;
    int inner = 1;
    for (int i = dim+1; i < int(a.output.ndim()); ++i) inner *= a.output.size(i);
    launch_bang_softmax_backward_storage({
        array_of(a.grad_output), array_of(a.output), array_of(a.grad_input),
        int(a.output.numel() / a.output.size(dim)), int(a.output.size(dim)), inner},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
