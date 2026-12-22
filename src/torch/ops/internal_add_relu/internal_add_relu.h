#ifndef INFINI_OPS_TORCH_INTERNAL_ADD_RELU_H_
#define INFINI_OPS_TORCH_INTERNAL_ADD_RELU_H_

#include "base/internal_add_relu.h"

namespace infini::ops {

template <Device::Type kDev>
class Operator<internal::AddRelu, kDev, 8> : public internal::AddRelu {
 public:
  using internal::AddRelu::AddRelu;

  void operator()(const Tensor input, const Tensor other, const double alpha,
                  Tensor out) const override;
};

}  // namespace infini::ops

#endif
