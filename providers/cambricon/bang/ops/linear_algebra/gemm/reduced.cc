#include "../../matrix.h"

void launch_bang_gemm_reduced(BangProduct, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
#include "../bf16_short_bmm.h"
void launch_bang_gemm_reduced(BangProduct a, cnrtQueue_t queue) {
  if (launch_short_bmm(a, queue)) return;
  const cnrtDim3_t grid = {4, 8, 1};
  matrix_product<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/gemm.h>
namespace {
struct Native final : MatrixProduct<contracts::Gemm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.a.dtype() != DataType::kFloat16 && a.a.dtype() != DataType::kBFloat16)
      return Support::No("reduced GEMM requires FP16 or BF16 left operand");
    // Both flags grant permission. A single FP32 reduction is valid under
    // every reduced-storage policy, even when split-K is explicitly disabled.
    return accepts(ctx, a, a.a, a.y, v.trans_a.value_or(0));
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_gemm_reduced(describe(a.a, a.b, a.y, nullptr, v.alpha.value_or(1.f), 0.f,
                                      v.trans_a.value_or(0), v.trans_b.value_or(0)),
                             static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
