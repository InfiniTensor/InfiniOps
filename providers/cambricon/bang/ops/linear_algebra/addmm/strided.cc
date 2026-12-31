#include "../../matrix.h"

void launch_bang_addmm(BangProduct, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
void launch_bang_addmm(BangProduct a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  matrix_product<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/addmm.h>
namespace {
struct Native final : MatrixProduct<contracts::Addmm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return accepts(ctx, a, a.input, a.out);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    launch_bang_addmm(describe(a.input, a.other, a.out, &a.bias, v.alpha, v.beta),
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
// Keep this scalar kernel explicitly selectable. An optional Addmm
// primary must not enable it as a fallback for unrelated bindings.
INFINIOPS_IMPLEMENTATION(VARIANT, Native)
