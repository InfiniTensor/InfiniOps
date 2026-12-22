#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkMarkov : public Operator<DsparkMarkov> {
 public:
  DsparkMarkov(const Tensor logits, const Tensor id, const Tensor w1,
               const Tensor w2, const int64_t step, Tensor out) {}
  virtual void operator()(const Tensor logits, const Tensor id, const Tensor w1,
                          const Tensor w2, const int64_t step,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
