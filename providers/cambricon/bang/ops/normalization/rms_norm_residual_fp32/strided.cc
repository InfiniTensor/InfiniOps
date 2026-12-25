#include "../../numeric.h"

struct BangRmsNormResidualFp32 {
  BangArray input, residual, weight, post, out, residual_out;
  int rows, width;
  float eps;
};
void launch_bang_rms_norm_residual_fp32_strided(BangRmsNormResidualFp32, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_func__ float combined(const BangRmsNormResidualFp32 &a, int i) {
  const float x = load(a.input, i) + load(a.residual, i);
  return a.post.data ? x + load(a.post, i) : x;
}
__mlu_global__ void compute(BangRmsNormResidualFp32 a) {
  for (int r = taskId; r < a.rows; r += taskDim) {
    const int base = r * a.width;
    float sum = 0.f;
    for (int j = 0; j < a.width; ++j) {
      const float x = combined(a, base + j);
      sum += x * x;
    }
    const float inv = 1.f / sqrtf(sum / a.width + a.eps);
    for (int j = 0; j < a.width; ++j) {
      const float x = combined(a, base + j);
      store(a.out, base + j, x * inv * load(a.weight, j));
      store(a.residual_out, base + j, x);
    }
  }
}
} // namespace
void launch_bang_rms_norm_residual_fp32_strided(BangRmsNormResidualFp32 a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/rms_norm_residual_fp32.h>
namespace {
struct Native final : Numeric<contracts::RmsNormResidualFp32> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    launch_bang_rms_norm_residual_fp32_strided({array_of(a.input), array_of(a.residual), array_of(a.weight),
        array_of(a.post_residual), array_of(a.out), array_of(a.residual_out),
        int(a.input.size(0)), int(a.input.size(1)), float(v.eps)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
