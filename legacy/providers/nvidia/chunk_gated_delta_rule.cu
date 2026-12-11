#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/chunk_gated_delta_rule/engine.h"

namespace infini::ops {
namespace {
class NvidiaChunkDelta final : public ChunkGatedDeltaRule {
public:
  NvidiaChunkDelta(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor initial_state,
                  std::optional<Tensor> cu_seqlens, std::optional<Tensor> initial_state_indices,
                  std::optional<Tensor> final_state_indices, Tensor out, std::optional<Tensor> final_state,
                  bool use_qk_l2norm, std::size_t chunk_size)
      : ChunkGatedDeltaRule(q, k, v, g, beta, initial_state, cu_seqlens, initial_state_indices,
                            final_state_indices, out, final_state, use_qk_l2norm, chunk_size),
        execution_(prepare_execution()) {}

  std::size_t workspace_size_in_bytes() const override { return execution_.workspace_size_in_bytes(); }

  void operator()(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor initial_state,
                  std::optional<Tensor> cu_seqlens, std::optional<Tensor> initial_state_indices,
                  std::optional<Tensor> final_state_indices, Tensor out, std::optional<Tensor> final_state,
                  bool use_qk_l2norm, std::size_t chunk_size) const override {
    const Views views{q, k, v, g, beta, initial_state, cu_seqlens, initial_state_indices,
                      final_state_indices, out, final_state};
    CheckInvocation(views, use_qk_l2norm, chunk_size);
    execution_.run<true>(device_.index(), static_cast<cudaStream_t>(stream_), workspace_,
                         workspace_size_in_bytes_, [&views] {
      nvidia_chunk_delta::Buffers buffers{};
      for (std::size_t i = 0; i < views.size(); ++i)
        buffers[i] = views[i] ? views[i]->data() : nullptr;
      return buffers;
    });
  }

private:
  nvidia_chunk_delta::Execution prepare_execution() const {
    nvidia_chunk_delta::Views views{};
    for (std::size_t i = 0; i < metadata_.size(); ++i)
      views[i] = metadata_[i] ? &*metadata_[i] : nullptr;
    return nvidia_chunk_delta::Execution::prepare_legacy(
        device_, {B_, Hv_, D_, data_type_, gate_type_}, Hk_, views, norm_);
  }
  nvidia_chunk_delta::Execution execution_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_chunk_gated_delta_rule_0(Registry &registry) {
  compat::add_overload<ChunkGatedDeltaRule, NvidiaChunkDelta, compat::ChunkGatedDeltaRuleOverload0>(
      registry, "ChunkGatedDeltaRule", "lm.native.nvidia.chunk_gated_delta_rule.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
