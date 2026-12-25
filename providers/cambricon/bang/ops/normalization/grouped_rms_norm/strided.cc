#include "../../numeric.h"

struct BangGroupedRmsNorm {
  BangArray input, weight, out;
  int groups, width, group;
  float eps;
};
void launch_bang_grouped_rms_norm_strided(BangGroupedRmsNorm, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangGroupedRmsNorm a) {
  for (int g = taskId; g < a.groups; g += taskDim) {
    const int base = g * a.group;
    float sum = 0.f;
    for (int j = 0; j < a.group; ++j) {
      const float x = load(a.input, base + j);
      sum += x * x;
    }
    const float inv = 1.f / sqrtf(sum / a.group + a.eps);
    for (int j = 0; j < a.group; ++j)
      store(a.out, base + j, load(a.input, base + j) * inv * load(a.weight, (base + j) % a.width));
  }
}
} // namespace
void launch_bang_grouped_rms_norm_strided(BangGroupedRmsNorm a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/grouped_rms_norm.h>
namespace {
struct Native final : Numeric<contracts::GroupedRmsNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (v.group_size <= 0 || v.group_size > INT32_MAX) return Support::No("positive int32 group required");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    launch_bang_grouped_rms_norm_strided({array_of(a.input), array_of(a.weight), array_of(a.out),
        int(a.out.numel() / v.group_size), int(a.input.size(-1)), int(v.group_size), float(v.eps)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
