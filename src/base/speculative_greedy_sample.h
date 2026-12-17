#ifndef INFINI_OPS_BASE_SPECULATIVE_GREEDY_SAMPLE_H_
#define INFINI_OPS_BASE_SPECULATIVE_GREEDY_SAMPLE_H_

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

// One draft per request. Verification always emits the target token and emits
// the bonus token only when the draft matches. Unused output slots contain -1.
class SpeculativeGreedySample : public Operator<SpeculativeGreedySample> {
 public:
  static constexpr bool kAutomaticDefault = true;

  SpeculativeGreedySample(const Tensor draft, const Tensor target,
                          const Tensor bonus, Tensor tokens,
                          Tensor valid_counts) {}

  virtual void operator()(const Tensor draft, const Tensor target,
                          const Tensor bonus, Tensor tokens,
                          Tensor valid_counts) const = 0;
};

}  // namespace infini::ops

#endif
