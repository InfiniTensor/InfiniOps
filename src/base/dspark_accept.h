#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkAccept : public Operator<DsparkAccept> {
 public:
  DsparkAccept(const Tensor candidate, const Tensor verified, Tensor count) {}
  virtual void operator()(const Tensor candidate, const Tensor verified,
                          Tensor count) const = 0;
};
}  // namespace infini::ops
