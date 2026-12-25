#include "../../numeric.h"

struct BangGroupedWeightedAdd {
  BangArray hyper, block, injection, out;
  int count, width, groups;
};
void launch_bang_grouped_weighted_add_strided(BangGroupedWeightedAdd, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangGroupedWeightedAdd a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int g = i / a.width;
    const int j = g / a.groups * a.width + i % a.width;
    const float update = round_storage(load(a.block, j) * load(a.injection, g), a.block.type);
    store(a.out, i, load(a.hyper, i) + update);
  }
}
} // namespace
void launch_bang_grouped_weighted_add_strided(BangGroupedWeightedAdd a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/grouped_weighted_add.h>
namespace {
struct Native final : Numeric<contracts::GroupedWeightedAdd> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.residual.numel()) return;
    launch_bang_grouped_weighted_add_strided({array_of(a.residual), array_of(a.block_output), array_of(a.injection_weight),
        array_of(a.out),
        int(a.residual.numel()), int(v.hidden_size), int(v.groups)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
