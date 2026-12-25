#include "../../numeric.h"

struct BangI8Gemm {
  BangArray left, right, left_scale, right_scale, bias, out;
  int count, depth, cols;
};
void launch_bang_i8_gemm_strided(BangI8Gemm, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangI8Gemm a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int row = i / a.cols, col = i % a.cols;
    int acc = 0;
    for (int k = 0; k < a.depth; ++k) {
      const int x = static_cast<const signed char *>(a.left.data)[physical(a.left, row * a.depth + k)];
      const int y = static_cast<const signed char *>(a.right.data)[physical(a.right, k * a.cols + col)];
      acc += x * y;
    }
    const float scale = load(a.left_scale, row) * load(a.right_scale, col);
    store(a.out, i, float(acc) * scale + (a.bias.data ? load(a.bias, i) : 0.f));
  }
}
} // namespace
void launch_bang_i8_gemm_strided(BangI8Gemm a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/i8_gemm.h>
namespace {
struct Native final : Numeric<contracts::I8Gemm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.a.size(-1) > INT32_MAX / (128 * 128) || a.c.numel() > (1u << 22) / a.a.size(-1))
      return Support::No("small int8 GEMM with safe int32 accumulation only");
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    launch_bang_i8_gemm_strided({array_of(a.a), array_of(a.b), array_of(a.a_scale),
        array_of(a.b_scale), array_of(a.bias), array_of(a.c), int(a.c.numel()),
        int(a.a.size(-1)), int(a.c.size(-1))},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
