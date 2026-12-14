#ifndef INFINI_OPS_BASE_MOE_TOKEN_PERMUTE_H_
#define INFINI_OPS_BASE_MOE_TOKEN_PERMUTE_H_

#include "operator.h"

namespace infini::ops {

class MoeTokenPermute : public Operator<MoeTokenPermute> {
 public:
  static constexpr bool kAutomaticDefault = true;

  MoeTokenPermute(const Tensor tokens, const Tensor indices,
                  Tensor out, Tensor sorted_indices) {}

  virtual void operator()(const Tensor tokens, const Tensor indices,
                  Tensor out, Tensor sorted_indices) const = 0;
};

}  // namespace infini::ops

#endif
