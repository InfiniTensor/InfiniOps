#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkPre : public Operator<DsparkPre> {
 public:
  DsparkPre(const Tensor x, const Tensor fn, const Tensor scale,
            const Tensor base, const Tensor norm, Tensor hidden, Tensor alpha,
            Tensor beta) {}
  virtual void operator()(const Tensor x, const Tensor fn, const Tensor scale,
                          const Tensor base, const Tensor norm, Tensor hidden,
                          Tensor alpha, Tensor beta) const = 0;
};
}  // namespace infini::ops
