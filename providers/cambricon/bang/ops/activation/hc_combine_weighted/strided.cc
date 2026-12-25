#include "../../numeric.h"

struct BangHcCombineWeighted {
  BangArray hyper, block, injection, out;
  int count, width, groups;
};
void launch_bang_hc_combine_weighted_strided(BangHcCombineWeighted, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangHcCombineWeighted a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int g = i / a.width;
    const int j = g / a.groups * a.width + i % a.width;
    const float update = round_storage(load(a.block, j) * load(a.injection, g), a.block.type);
    store(a.out, i, load(a.hyper, i) + update);
  }
}
} // namespace
void launch_bang_hc_combine_weighted_strided(BangHcCombineWeighted a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/hc_combine_weighted.h>
namespace {
struct Native final : Numeric<contracts::HcCombineWeighted> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.hyper_input.numel()) return;
    launch_bang_hc_combine_weighted_strided({array_of(a.hyper_input), array_of(a.block_output), array_of(a.injection_weight),
        array_of(a.out),
        int(a.hyper_input.numel()), int(v.hidden_size), int(v.hc_count)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
