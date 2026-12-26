#include "../../matrix.h"

void launch_bang_matmul(BangProduct, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
#include "../bf16_short_bmm.h"
void launch_bang_matmul(BangProduct a, cnrtQueue_t queue) {
  if (launch_short_bmm(a, queue)) return;
  const cnrtDim3_t grid = {4, 8, 1};
  matrix_product<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/matmul.h>
namespace {
struct Native final : MatrixProduct<contracts::Matmul> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return accepts(ctx, a, a.input, a.out);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    launch_bang_matmul(describe(a.input, a.other, a.out, nullptr, 1.f, 0.f),
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
