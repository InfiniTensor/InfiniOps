#include "../../numeric.h"

struct BangRowL2Normalize {
  BangArray input, out;
  int rows, width;
  float eps;
};
void launch_bang_row_l2_normalize_strided(BangRowL2Normalize, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangRowL2Normalize a) {
  for (int r = taskId; r < a.rows; r += taskDim) {
    const int base = r * a.width;
    float sum = 0.f;
    for (int j = 0; j < a.width; ++j) {
      const float x = load(a.input, base + j);
      sum += x * x;
    }
    const float norm = round_storage(sqrtf(sum), a.input.type);
    const float eps = round_storage(a.eps, a.input.type);
    const float denom = norm < eps ? eps : norm;
    for (int j = 0; j < a.width; ++j)
      store(a.out, base + j, load(a.input, base + j) / denom);
  }
}
} // namespace
void launch_bang_row_l2_normalize_strided(BangRowL2Normalize a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/row_l2_normalize.h>
namespace {
struct Native final : Numeric<contracts::RowL2Normalize> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    launch_bang_row_l2_normalize_strided({array_of(a.input), array_of(a.out),
        int(a.input.size(0)), int(a.input.size(1)), float(v.eps)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
