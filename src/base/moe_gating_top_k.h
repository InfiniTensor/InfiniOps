#ifndef INFINI_OPS_BASE_MOE_GATING_TOP_K_H_
#define INFINI_OPS_BASE_MOE_GATING_TOP_K_H_

#include "operator.h"

namespace infini::ops {

// Unbiased softmax routing. The implementation returns top-k weights in the
// input dtype and expert indices in int32. Scratch is FP32 with logits' shape.
class MoeGatingTopK : public Operator<MoeGatingTopK> {
 public:
  static constexpr bool kAutomaticDefault = true;

  MoeGatingTopK(const Tensor logits, bool renormalize, Tensor weights,
                Tensor experts, Tensor scratch) {}

  virtual void operator()(const Tensor logits, bool renormalize,
                          Tensor weights, Tensor experts,
                          Tensor scratch) const = 0;
};

}  // namespace infini::ops

#endif
