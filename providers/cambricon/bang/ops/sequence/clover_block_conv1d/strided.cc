#include "../../inference.h"

struct BangCloverBlockConv1d {
  BangArray input, state, indices, weight, valid, right_weight, out;
  int n, block;
};
void launch_bang_clover_block_conv1d_strided(BangCloverBlockConv1d, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangCloverBlockConv1d a) {
  for (int i = taskId; i < a.n; i += taskDim) {
    const int channels = a.out.shape[1], row = i / channels, c = i % channels;
    const int b = row / a.block, slot = read_index(a.indices, b, a.state.shape[0]);
    float x = 0;
    if (slot >= 0 && flag(a.valid, row)) {
      for (int d = -3; d <= 3; ++d) {
        const int j = row + d - b*a.block;
        if (j >= a.block || (j >= 0 && !flag(a.valid, row+d))) continue;
        const float tap = d > 0 ? load(a.right_weight, 3*c+d-1) : load(a.weight, 4*c+d+3);
        x += tap * (j < 0 ? load(a.state, (slot*channels+c)*3+j+3)
                           : load(a.input, (row+d)*channels+c));
      }
    }
    store(a.out, i, x*logistic(x));
  }
}
} // namespace
void launch_bang_clover_block_conv1d_strided(BangCloverBlockConv1d a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/clover_block_conv1d.h>
namespace {
struct Native final : Numeric<contracts::CloverBlockConv1d> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU CloverBlockConv1d exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && v.block_size <= INT32_MAX;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_clover_block_conv1d_strided({
        array_of(a.input), array_of(a.state), array_of(a.indices),
        array_of(a.weight), array_of(a.valid), array_of(a.right_weight),
        array_of(a.out), int(a.out.numel()), int(v.block_size)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
