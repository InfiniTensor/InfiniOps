#include "../../sequence_steps.h"

struct BangChunkGatedDeltaRule {
  BangArray q, k, v, g, beta, initial_state, out, final_state;
  BangSequence window;
  bool normalize;
};
void launch_bang_chunk_gated_delta_rule_strided(BangChunkGatedDeltaRule, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangChunkGatedDeltaRule a) {
  delta(a.window, a.q, a.k, a.v, a.g, a.beta, a.initial_state,
        a.final_state.rank ? a.final_state : a.initial_state, a.out, a.normalize);
}
} // namespace
void launch_bang_chunk_gated_delta_rule_strided(BangChunkGatedDeltaRule a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/chunk_gated_delta_rule.h>
namespace {
struct Native final : Numeric<contracts::ChunkGatedDeltaRule> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU ChunkGatedDeltaRule exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && (a.cu_seqlens ? a.cu_seqlens->numel()-1 : a.q.size(0)) <= (1u << 20) &&
           a.q.size(3) <= 256 && (a.cu_seqlens ? a.cu_seqlens->numel()-1 : a.q.size(0)) * a.v.size(2) * a.v.size(3) <= (1u << 22);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_chunk_gated_delta_rule_strided({
        array_of(a.q), array_of(a.k), array_of(a.v),
        array_of(a.g), array_of(a.beta), array_of(a.initial_state),
        array_of(a.out), array_of(a.final_state), {array_of(a.initial_state_indices), array_of(a.final_state_indices), array_of(a.cu_seqlens),
         int(a.cu_seqlens ? a.cu_seqlens->numel()-1 : a.q.size(0)),
         int(a.q.size(1)), int(a.initial_state.size(0))}, v.use_qk_l2norm},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
