#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkIncrement : public Operator<DsparkIncrement> {
 public:
  DsparkIncrement(const Tensor delta, Tensor start) {}
  virtual void operator()(const Tensor delta, Tensor start) const = 0;
};
}  // namespace infini::ops
