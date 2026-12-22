#ifndef INFINI_OPS_CAUSAL_CONV1D_SILU_H_
#define INFINI_OPS_CAUSAL_CONV1D_SILU_H_

#include "operator.h"

namespace infini::ops {
// Dense FP32 causal K=4 convolution, followed by SiLU. Updates the first
// batch rows of the three-sample history in-place.
class CausalConv1dSilu : public Operator<CausalConv1dSilu> {
 public:
  CausalConv1dSilu(const Tensor x, const Tensor weight,
                   const std::optional<Tensor> bias, Tensor state, Tensor out) {
  }
  virtual void operator()(const Tensor x, const Tensor weight,
                          const std::optional<Tensor> bias, Tensor state,
                          Tensor out) const = 0;
};
}  // namespace infini::ops

#endif
