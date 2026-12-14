#ifndef INFINI_OPS_TORCH_POW_BACKWARD_H_
#define INFINI_OPS_TORCH_POW_BACKWARD_H_

#include "base/pow_backward.h"

namespace infini::ops {

template <Device::Type kDev>
class Operator<PowBackward, kDev, 1> : public PowBackward {
 public:
  Operator(const Tensor grad_output, const Tensor input, const double scalar,
           const bool scalar_is_base, Tensor grad_input);

  void operator()(const Tensor grad_output, const Tensor input,
                  const double scalar, const bool scalar_is_base,
                  Tensor grad_input) const override;

  Operator(const Tensor grad_output, const Tensor input, const double exponent,
           Tensor grad_input);

  void operator()(const Tensor grad_output, const Tensor input,
                  const double exponent, Tensor grad_input) const override;

  Operator(const Tensor grad_output, const double base, const Tensor exponent,
           Tensor grad_exponent);

  void operator()(const Tensor grad_output, const double base,
                  const Tensor exponent, Tensor grad_exponent) const override;

  Operator(const Tensor grad_output, const Tensor input, const Tensor exponent,
           Tensor grad_input, Tensor grad_exponent);

  void operator()(const Tensor grad_output, const Tensor input,
                  const Tensor exponent, Tensor grad_input,
                  Tensor grad_exponent) const override;
};

}  // namespace infini::ops

#endif
