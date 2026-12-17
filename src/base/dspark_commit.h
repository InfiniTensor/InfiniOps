#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkCommit : public Operator<DsparkCommit> {
 public:
  DsparkCommit(const Tensor verified, const Tensor count, Tensor token,
               Tensor start) {}
  virtual void operator()(const Tensor verified, const Tensor count,
                          Tensor token, Tensor start) const = 0;
};
}  // namespace infini::ops
