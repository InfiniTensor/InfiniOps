#pragma once

#include "operator.h"

namespace infini::ops {

// Permute token/expert pairs into local expert order. expert_map maps global
// expert IDs to local IDs (-1 rejects a route). Without a map, first_expert
// denotes the start of a contiguous local expert range. Offsets and both row
// maps use INT32. Optional permuted_weights supplies BF16 routing weights for
// the fused expert GEMM path. Only rows before the last offset are defined.
class MoePermute : public Operator<MoePermute> {
 public:
  MoePermute(const Tensor hidden_states, const Tensor topk_ids,
             const std::optional<Tensor> expert_map, int64_t first_expert,
             const std::optional<Tensor> topk_weights,
             Tensor permuted_hidden_states, Tensor expert_first_token_offset,
             Tensor inv_permuted_idx, std::optional<Tensor> permuted_idx,
             std::optional<Tensor> permuted_weights) {}
  virtual void operator()(const Tensor hidden_states, const Tensor topk_ids,
                          const std::optional<Tensor> expert_map,
                          int64_t first_expert,
                          const std::optional<Tensor> topk_weights,
                          Tensor permuted_hidden_states,
                          Tensor expert_first_token_offset,
                          Tensor inv_permuted_idx,
                          std::optional<Tensor> permuted_idx,
                          std::optional<Tensor> permuted_weights) const = 0;
};

}  // namespace infini::ops
