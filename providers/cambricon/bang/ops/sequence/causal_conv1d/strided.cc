#include "../../sequence_steps.h"

struct BangCausalConv1d {
  BangArray input, weight, conv_state, out, bias, final_conv_state;
  BangSequence window;
  int dilation;
};
void launch_bang_causal_conv1d_strided(BangCausalConv1d, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangCausalConv1d a) {
  causal_filter(a.window, a.input, a.weight, a.bias, a.conv_state,
                a.final_conv_state.rank ? a.final_conv_state : a.conv_state, a.out, a.dilation);
}
} // namespace
void launch_bang_causal_conv1d_strided(BangCausalConv1d a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/causal_conv1d.h>
namespace {
struct Native final : Numeric<contracts::CausalConv1d> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU CausalConv1d exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && (a.cu_seqlens ? a.cu_seqlens->numel()-1 : a.input.size(0)) <= (1u << 20) &&
           (a.cu_seqlens ? a.cu_seqlens->numel()-1 : a.input.size(0)) * a.input.size(2) <= (1u << 22);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_causal_conv1d_strided({
        array_of(a.input), array_of(a.weight), array_of(a.conv_state),
        array_of(a.out), array_of(a.bias), array_of(a.final_conv_state),
        {array_of(a.initial_state_indices), array_of(a.final_state_indices), array_of(a.cu_seqlens),
         int(a.cu_seqlens ? a.cu_seqlens->numel()-1 : a.input.size(0)),
         int(a.input.size(1)), int(a.conv_state.size(0))}, 1},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
