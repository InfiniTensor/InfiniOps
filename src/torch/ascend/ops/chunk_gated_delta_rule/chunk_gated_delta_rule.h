#ifndef INFINI_OPS_TORCH_ASCEND_CHUNK_GATED_DELTA_RULE_H_
#define INFINI_OPS_TORCH_ASCEND_CHUNK_GATED_DELTA_RULE_H_

#include "base/chunk_gated_delta_rule.h"

namespace infini::ops {

template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kAscend, 1>
    : public ChunkGatedDeltaRule {
 public:
  Operator(const Tensor q, const Tensor k, const Tensor v, const Tensor g,
           const Tensor beta, Tensor initial_state,
           const std::optional<Tensor> cu_seqlens,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, Tensor out,
           std::optional<Tensor> final_state, bool use_qk_l2norm,
           size_t chunk_size);

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state, bool use_qk_l2norm,
                  size_t chunk_size) const override;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_TORCH_ASCEND_CHUNK_GATED_DELTA_RULE_H_
