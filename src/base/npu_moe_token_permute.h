#ifndef INFINI_OPS_BASE_NPU_MOE_TOKEN_PERMUTE_H_
#define INFINI_OPS_BASE_NPU_MOE_TOKEN_PERMUTE_H_

#include "operator.h"

namespace infini::ops {

class NpuMoeTokenPermute : public Operator<NpuMoeTokenPermute> {
 public:
  static constexpr bool kAutomaticDefault = true;

  NpuMoeTokenPermute(const Tensor tokens, const Tensor indices, Tensor out,
                     Tensor sorted_indices) {}

  NpuMoeTokenPermute(const Tensor tokens, const Tensor indices,
                     const std::optional<int64_t> num_out_tokens,
                     const bool padded_mode, Tensor out,
                     Tensor sorted_indices) {}
  virtual void operator()(const Tensor tokens, const Tensor indices,
                          const std::optional<int64_t> num_out_tokens,
                          const bool padded_mode, Tensor out,
                          Tensor sorted_indices) const = 0;

  virtual void operator()(const Tensor tokens, const Tensor indices, Tensor out,
                          Tensor sorted_indices) const = 0;
};

}  // namespace infini::ops

#endif
