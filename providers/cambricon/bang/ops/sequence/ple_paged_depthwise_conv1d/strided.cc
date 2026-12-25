#include "../../sequence_steps.h"

struct BangPlePagedDepthwiseConv1d {
  BangArray input, weight, state, out;
  BangSequence window;
  int dilation;
};
void launch_bang_ple_paged_depthwise_conv1d_strided(BangPlePagedDepthwiseConv1d, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangPlePagedDepthwiseConv1d a) {
  causal_filter(a.window, a.input, a.weight, {}, a.state, a.state, a.out, a.dilation);
}
} // namespace
void launch_bang_ple_paged_depthwise_conv1d_strided(BangPlePagedDepthwiseConv1d a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/ple_paged_depthwise_conv1d.h>
namespace {
struct Native final : Numeric<contracts::PlePagedDepthwiseConv1d> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU PlePagedDepthwiseConv1d exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && (a.input.size(0)) <= (1u << 20) &&
           (a.input.size(0)) * a.input.size(2) <= (1u << 22) && v.dilation <= INT32_MAX;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_ple_paged_depthwise_conv1d_strided({
        array_of(a.input), array_of(a.weight), array_of(a.state),
        array_of(a.out), {array_of(a.init_indices), array_of(a.final_indices), {},
         int(a.input.size(0)),
         int(a.input.size(1)), int(a.state.size(0))}, int(v.dilation)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
