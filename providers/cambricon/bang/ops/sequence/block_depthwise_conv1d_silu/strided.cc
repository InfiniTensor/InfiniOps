#include "../../inference.h"

struct BangBlockDepthwiseConv1dSilu {
  BangArray input, state, indices, weight, valid, right_weight, out;
  int n, block;
};
void launch_bang_block_depthwise_conv1d_silu_strided(BangBlockDepthwiseConv1dSilu, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangBlockDepthwiseConv1dSilu a) {
  for (int i = taskId; i < a.n; i += taskDim) {
    const int channels = a.out.shape[1], row = i / channels, c = i % channels;
    const int b = row / a.block, slot = read_index(a.indices, b, a.state.shape[0]);
    float x = 0;
    if (slot >= 0 && flag(a.valid, row)) {
      const int past = a.state.shape[2], future = a.right_weight.shape[2];
      for (int d = -past; d <= future; ++d) {
        const int j = row + d - b*a.block;
        if (j >= a.block || (j >= 0 && !flag(a.valid, row+d))) continue;
        const float tap = d > 0 ? load(a.right_weight, future*c+d-1) : load(a.weight, (past+1)*c+d+past);
        x += tap * (j < 0 ? load(a.state, (slot*channels+c)*past+j+past)
                           : load(a.input, (row+d)*channels+c));
      }
    }
    store(a.out, i, x*logistic(x));
  }
}
} // namespace
void launch_bang_block_depthwise_conv1d_silu_strided(BangBlockDepthwiseConv1dSilu a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/block_depthwise_conv1d_silu.h>
namespace {
struct Native final : Numeric<contracts::BlockDepthwiseConv1dSilu> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU BlockDepthwiseConv1dSilu exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && v.block_size <= INT32_MAX;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_block_depthwise_conv1d_silu_strided({
        array_of(a.input), array_of(a.state), array_of(a.indices),
        array_of(a.weight), array_of(a.valid), array_of(a.right_weight),
        array_of(a.out), int(a.out.numel()), int(v.block_size)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
