#ifndef INFINI_OPS_BASE_MOE_TOKEN_UNPERMUTE_H_
#define INFINI_OPS_BASE_MOE_TOKEN_UNPERMUTE_H_

#include "operator.h"
#include <optional>

namespace infini::ops {

class MoeTokenUnpermute : public Operator<MoeTokenUnpermute> {
 public:
  static constexpr bool kAutomaticDefault = true;

  MoeTokenUnpermute(const Tensor tokens, const Tensor indices,
                    const std::optional<Tensor> probabilities, Tensor out) {}

  virtual void operator()(const Tensor tokens, const Tensor indices,
                    const std::optional<Tensor> probabilities, Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
