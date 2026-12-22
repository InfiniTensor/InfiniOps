#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkPost : public Operator<DsparkPost> {
 public:
  DsparkPost(const Tensor x, const Tensor alpha, const Tensor beta,
             const Tensor residual, Tensor hidden) {}
  virtual void operator()(const Tensor x, const Tensor alpha, const Tensor beta,
                          const Tensor residual, Tensor hidden) const = 0;
};
}  // namespace infini::ops
