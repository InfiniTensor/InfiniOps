#include "../../numeric.h"

struct BangGroupedSigmoidMix {
  BangArray up, normed, logits, mixed, injection;
  int rows, width, groups;
};
void launch_bang_grouped_sigmoid_mix_strided(BangGroupedSigmoidMix, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangGroupedSigmoidMix a) {
  for (int i = taskId; i < a.rows * a.width; i += taskDim) {
    const int r = i / a.width, d = i % a.width;
    float value = 0.f;
    for (int g = 0; g < a.groups; ++g) {
      const int j = (r * a.groups + g) * a.width + d;
      const float logit = load(a.up, j);
      const float gate = round_storage(1.f / (1.f + expf(-logit)), a.normed.type);
      value += gate * load(a.normed, j);
    }
    store(a.mixed, i, value / a.groups);
  }
  for (int i = taskId; i < a.rows * a.groups; i += taskDim)
    store(a.injection, i, 2.f / (1.f + expf(-load(a.logits, i))));
}
} // namespace
void launch_bang_grouped_sigmoid_mix_strided(BangGroupedSigmoidMix a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/grouped_sigmoid_mix.h>
namespace {
struct Native final : Numeric<contracts::GroupedSigmoidMix> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.mixed_out.numel()) return;
    launch_bang_grouped_sigmoid_mix_strided({array_of(a.up), array_of(a.normed), array_of(a.inject_logits),
        array_of(a.mixed_out), array_of(a.inject_out), int(a.mixed_out.numel() / v.hidden_size),
        int(v.hidden_size), int(v.groups)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
