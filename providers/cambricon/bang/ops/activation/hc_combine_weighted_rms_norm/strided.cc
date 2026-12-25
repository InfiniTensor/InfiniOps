#include "../../numeric.h"

struct BangHcCombineWeightedRmsNorm {
  BangArray hyper, block, injection, out, weight, normed;
  int count, width, groups;
  float eps;
};
void launch_bang_hc_combine_weighted_rms_norm_strided(BangHcCombineWeightedRmsNorm, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangHcCombineWeightedRmsNorm a) {
  for (int g = taskId; g < a.count / a.width; g += taskDim) {
    const int r = g / a.groups;
    const float inj = load(a.injection, g);
    float sum = 0.f;
    for (int j = 0; j < a.width; ++j) {
      const int i = g * a.width + j;
      const float block = round_storage(load(a.block, r * a.width + j) * inj, a.block.type);
      const float value = round_storage(load(a.hyper, i) + block, a.out.type);
      store(a.out, i, value);
      sum += value * value;
    }
    const float inv = 1.f / sqrtf(sum / a.width + a.eps);
    for (int j = 0; j < a.width; ++j) {
      const int i = g * a.width + j;
      store(a.normed, i, load(a.out, i) * inv * load(a.weight, (g % a.groups) * a.width + j));
    }
  }
}
} // namespace
void launch_bang_hc_combine_weighted_rms_norm_strided(BangHcCombineWeightedRmsNorm a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/hc_combine_weighted_rms_norm.h>
namespace {
struct Native final : Numeric<contracts::HcCombineWeightedRmsNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.hyper_input.numel()) return;
    launch_bang_hc_combine_weighted_rms_norm_strided({array_of(a.hyper_input), array_of(a.block_output), array_of(a.injection_weight),
        array_of(a.combined), array_of(a.weight), array_of(a.normed),
        int(a.hyper_input.numel()), int(v.hidden_size), int(v.hc_count), float(v.eps)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
