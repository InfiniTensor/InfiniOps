#include "../../experts.h"

void launch_bang_deepseek_moe_strided(BangExperts, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
void launch_bang_deepseek_moe_strided(BangExperts a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  expert_projection<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/deepseek_moe.h>
namespace {
struct Native final : Numeric<contracts::DeepseekMoe> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU DeepseekMoe exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.hidden.size(1) <= 2048 && a.gate.size() <= 4 && a.gate[0].size(0) <= 2048;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    BangExperts desc{};
    desc.input = array_of(a.hidden);
    desc.output = array_of(a.output);
    desc.weights = array_of(a.weights);
    desc.ids = array_of(a.ids);
    desc.experts = int(a.gate.size());
    desc.inner = int(a.gate[0].size(0));
    for (int i = 0; i < desc.experts; ++i) {
      desc.gate[i] = array_of(a.gate[i]);
      desc.up[i] = array_of(a.up[i]);
      desc.down[i] = array_of(a.down[i]);
    }
    launch_bang_deepseek_moe_strided(desc, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
