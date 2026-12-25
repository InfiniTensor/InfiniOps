#include "../../experts.h"

void launch_bang_moe_fused_dense_strided(BangExperts, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
void launch_bang_moe_fused_dense_strided(BangExperts a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  expert_projection<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/moe_fused_dense.h>
namespace {
struct Native final : Numeric<contracts::MoeFusedDense> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU MoeFusedDense exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.hidden.size(1) <= 2048 && a.w2.size(2) <= 2048;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    BangExperts desc{};
    desc.input = array_of(a.hidden);
    desc.output = array_of(a.output);
    desc.weights = array_of(a.weights);
    desc.ids = array_of(a.ids);
    desc.w13 = array_of(a.w13);
    desc.w2 = array_of(a.w2);
    desc.experts = int(a.w2.size(0));
    desc.inner = int(a.w2.size(2));
    desc.bias1 = array_of(a.bias1);
    desc.bias2 = array_of(a.bias2);
    launch_bang_moe_fused_dense_strided(desc, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
