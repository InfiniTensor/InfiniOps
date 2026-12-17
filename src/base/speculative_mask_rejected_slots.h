#ifndef INFINI_OPS_BASE_SPECULATIVE_MASK_REJECTED_SLOTS_H_
#define INFINI_OPS_BASE_SPECULATIVE_MASK_REJECTED_SLOTS_H_

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class SpeculativeMaskRejectedSlots
    : public Operator<SpeculativeMaskRejectedSlots> {
 public:
  static constexpr bool kAutomaticDefault = true;

  SpeculativeMaskRejectedSlots(const Tensor slots, const Tensor accepted_counts,
                               Tensor output) {}

  virtual void operator()(const Tensor slots, const Tensor accepted_counts,
                          Tensor output) const = 0;
};

}  // namespace infini::ops

#endif
