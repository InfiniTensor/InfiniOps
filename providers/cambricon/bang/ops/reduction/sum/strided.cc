#include "../../numeric.h"

struct BangSum {
  BangArray input, out;
  int rows, width, inner;
};
void launch_bang_sum_strided(BangSum, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangSum a) {
  for (int i = taskId; i < a.rows; i += taskDim) {
    const int base = i / a.inner * a.width * a.inner + i % a.inner;
    float sum = 0.f;
    for (int j = 0; j < a.width; ++j) sum += load(a.input, base + j * a.inner);
    store(a.out, i, sum);
  }
}
} // namespace
void launch_bang_sum_strided(BangSum a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/sum.h>
namespace {
struct Native final : Numeric<contracts::Sum> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!a.input.numel() || !v.dim || v.dim->size() != 1 || !a.input.ndim())
      return Support::No("nonempty single-axis reduction only");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto dim = (*v.dim)[0];
    const int axis = dim < 0 ? int(a.input.ndim()) + dim : dim;
    const int width = a.input.size(axis);
    int inner = 1;
    for (int i = axis + 1; i < int(a.input.ndim()); ++i) inner *= a.input.size(i);
    launch_bang_sum_strided({array_of(a.input), array_of(a.out), int(a.out.numel()), width, inner},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
