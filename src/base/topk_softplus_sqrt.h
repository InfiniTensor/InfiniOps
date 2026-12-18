#pragma once

#include "operator.h"

namespace infini::ops {

class TopkSoftplusSqrt : public Operator<TopkSoftplusSqrt> {
 public:
  // Uses sqrt(softplus(gating_output)) as the expert score. A correction bias
  // affects selection only. With input_ids and tid2eid, the table supplies
  // expert IDs instead. router_weight optionally projects only selected experts
  // in that mode, with hidden states supplied in place of gating logits.
  // token_expert_indices (when requested) stores token + route * num_tokens.
  TopkSoftplusSqrt(const Tensor gating_output, bool renormalize,
                   double routed_scaling_factor,
                   const std::optional<Tensor> correction_bias,
                   const std::optional<Tensor> input_ids,
                   const std::optional<Tensor> tid2eid,
                   const std::optional<Tensor> is_padding,
                   const std::optional<Tensor> router_weight,
                   Tensor topk_weights, Tensor topk_ids,
                   std::optional<Tensor> token_expert_indices) {}

  virtual void operator()(const Tensor gating_output, bool renormalize,
                          double routed_scaling_factor,
                          const std::optional<Tensor> correction_bias,
                          const std::optional<Tensor> input_ids,
                          const std::optional<Tensor> tid2eid,
                          const std::optional<Tensor> is_padding,
                          const std::optional<Tensor> router_weight,
                          Tensor topk_weights, Tensor topk_ids,
                          std::optional<Tensor> token_expert_indices) const = 0;
};

}  // namespace infini::ops
