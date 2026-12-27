#ifndef INFINI_OPS_BASE_SPECULATIVE_PREPARE_SINGLE_DRAFT_H_
#define INFINI_OPS_BASE_SPECULATIVE_PREPARE_SINGLE_DRAFT_H_

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

// Each request has two contiguous verification rows. Keep the second KV
// slot and select its logits only if its draft matches the first target token.
class SpeculativePrepareSingleDraft
    : public Operator<SpeculativePrepareSingleDraft> {
 public:
  static constexpr bool kAutomaticDefault = true;

  SpeculativePrepareSingleDraft(const Tensor slots, const Tensor input_ids,
                                const Tensor target_ids, Tensor masked_slots,
                                Tensor indices) {}

  virtual void operator()(const Tensor slots, const Tensor input_ids,
                          const Tensor target_ids, Tensor masked_slots,
                          Tensor indices) const = 0;
};

}  // namespace infini::ops

#endif
