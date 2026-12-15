#ifndef INFINI_OPS_BASE_MOE_LOCAL_COMBINE_H_
#define INFINI_OPS_BASE_MOE_LOCAL_COMBINE_H_

#include "operator.h"

namespace infini::ops {

class MoeLocalCombine : public Operator<MoeLocalCombine> {
 public:
  static constexpr bool kAutomaticDefault = true;

  MoeLocalCombine(const Tensor projected, const Tensor indices,
                  const Tensor scores, Tensor out) {}

  virtual void operator()(const Tensor projected, const Tensor indices,
                          const Tensor scores, Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
