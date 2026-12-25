#include "../../matrix.h"

void launch_bang_gemm_accumulate(BangProduct, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
void launch_bang_gemm_accumulate(BangProduct a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  matrix_product<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/gemm_accumulate.h>
namespace {
struct Native final : MatrixProduct<contracts::GemmAccumulate> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return accepts(ctx, a, a.a, a.y, v.trans_a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.y.numel()) return;
    launch_bang_gemm_accumulate(describe(a.a, a.b, a.y, &a.y, v.alpha, v.beta, v.trans_a, v.trans_b),
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
