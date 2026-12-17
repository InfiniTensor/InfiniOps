#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkTpGreedy : public Operator<DsparkTpGreedy> {
 public:
  DsparkTpGreedy(const Tensor logits, const int64_t rank, Tensor out) {}
  virtual void operator()(const Tensor logits, const int64_t rank,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
