#ifndef INFINI_OPS_BASE_NPU_MOE_TOKEN_UNPERMUTE_H_
#define INFINI_OPS_BASE_NPU_MOE_TOKEN_UNPERMUTE_H_

#include <optional>

#include "operator.h"

namespace infini::ops {

class NpuMoeTokenUnpermute : public Operator<NpuMoeTokenUnpermute> {
 public:
  static constexpr bool kAutomaticDefault = true;

  NpuMoeTokenUnpermute(const Tensor tokens, const Tensor indices,
                       const std::optional<Tensor> probabilities, Tensor out) {}

  NpuMoeTokenUnpermute(const Tensor permuted_tokens,
                       const Tensor sorted_indices,
                       const std::optional<Tensor> probs,
                       const bool padded_mode,
                       const std::optional<std::vector<int64_t>> restore_shape,
                       Tensor out) {}
  virtual void operator()(
      const Tensor permuted_tokens, const Tensor sorted_indices,
      const std::optional<Tensor> probs, const bool padded_mode,
      const std::optional<std::vector<int64_t>> restore_shape,
      Tensor out) const = 0;

  virtual void operator()(const Tensor tokens, const Tensor indices,
                          const std::optional<Tensor> probabilities,
                          Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
