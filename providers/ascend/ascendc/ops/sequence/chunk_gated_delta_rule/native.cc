#ifdef INFINIOPS_ASCEND_KERNEL
#include "../../device/delta.h"
extern "C" __global__ __aicore__ void infini_chunk_gated_delta_rule(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR state, GM_ADDR init,
    GM_ADDR dest, GM_ADDR offsets, GM_ADDR y, GM_ADDR final_state, int64_t requests, int64_t tokens,
    int64_t hk, int64_t hv, int64_t dk, int64_t dv, int64_t pool, int dtype, int gt, int it,
    int ot, int bt, int normalize) {
  using namespace infini_vector;
  delta_sequence(q, k, v, g, beta, state, init, dest, offsets, y, final_state, requests,
                 tokens, hk, hv, dk, dv, pool, dtype, gt, it, ot, bt, normalize);
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/chunk_gated_delta_rule.h>
#include "aclrtlaunch_infini_chunk_gated_delta_rule.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::ChunkGatedDeltaRule> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.q.size(3) <= 256 && dense(a.q) && dense(a.k) && dense(a.v) &&
                        dense(a.g) && dense(a.beta) && dense(a.out) && dense(a.initial_state) &&
                        (!a.initial_state_indices || dense(*a.initial_state_indices)) &&
                        (!a.final_state_indices || dense(*a.final_state_indices)) &&
                        (!a.final_state || dense(*a.final_state)) &&
                        (!a.cu_seqlens || dense(*a.cu_seqlens)))
        ? Support::Yes() : Support::No("AscendC ChunkGatedDeltaRule requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const auto &src = a.initial_state_indices;
    const auto &dst = a.final_state_indices;
    const Tensor *cu = a.cu_seqlens ? &*a.cu_seqlens : nullptr;
    check(aclrtlaunch_infini_chunk_gated_delta_rule(1, static_cast<aclrtStream>(c.stream),
        ptr(a.q), ptr(a.k), ptr(a.v), ptr(a.g), ptr(a.beta), ptr(a.initial_state),
        src ? ptr(*src) : nullptr, dst ? ptr(*dst) : nullptr, cu ? ptr(*cu) : nullptr, ptr(a.out),
        a.final_state ? ptr(*a.final_state) : ptr(a.initial_state), cu ? cu->numel() - 1 : a.q.size(0),
        a.q.size(1), a.q.size(2), a.v.size(2), a.q.size(3), a.v.size(3), a.initial_state.size(0),
        type(a.q), type(a.g), src ? type(*src) : 0, dst ? type(*dst) : 0, cu ? type(*cu) : 0,
        v.use_qk_l2norm));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
