#ifndef INFINI_OPS_BASE_RMS_NORM_SELF_H_
#define INFINI_OPS_BASE_RMS_NORM_SELF_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// BF16 x * rsqrt(mean(square(x)) + eps), with a BF16 tensor at each step.
// Unlike learned RmsNorm, this preserves the unweighted Q-norm rounding.
class RmsNormSelf : public Operator<RmsNormSelf> {
 public:
  static bool supports(const Tensor input, const float eps, const Tensor out) {
    return input.ndim() > 0 && input.size(-1) > 0 &&
           input.dtype() == DataType::kBFloat16 &&
           out.dtype() == input.dtype() && out.shape() == input.shape() &&
           out.device() == input.device() && input.IsContiguous() &&
           out.IsContiguous() && eps > 0;
  }

  RmsNormSelf(const Tensor input, const float eps, Tensor out) {
    assert(supports(input, eps, out));
  }

  virtual void operator()(const Tensor input, const float eps,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
