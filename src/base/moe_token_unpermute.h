#ifndef INFINI_OPS_BASE_MOE_TOKEN_UNPERMUTE_H_
#define INFINI_OPS_BASE_MOE_TOKEN_UNPERMUTE_H_

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class MoeTokenUnpermute
    : public Operator<MoeTokenUnpermute> {
 public:
  static constexpr bool kAutomaticDefault = true;

  MoeTokenUnpermute(Tensor out, const Tensor permuted_tokens,
                              const Tensor sorted_indices,
                              const Tensor probs) {}

  virtual void operator()(Tensor out, const Tensor permuted_tokens,
                          const Tensor sorted_indices,
                          const Tensor probs) const = 0;
};

}  // namespace infini::ops

#endif
