#pragma once

#include "operator.h"

namespace infini::ops {

// Restore token order and reduce expert rows, applying topk_weights when
// supplied. With no weights, the expert rows are already weighted.
class MoeUnpermute : public Operator<MoeUnpermute> {
 public:
  MoeUnpermute(const Tensor permuted_hidden_states,
               const std::optional<Tensor> topk_weights,
               const Tensor inv_permuted_idx,
               const std::optional<Tensor> expert_first_token_offset,
               Tensor out) {}
  virtual void operator()(const Tensor permuted_hidden_states,
                          const std::optional<Tensor> topk_weights,
                          const Tensor inv_permuted_idx,
                          const std::optional<Tensor> expert_first_token_offset,
                          Tensor out) const = 0;
};

}  // namespace infini::ops
