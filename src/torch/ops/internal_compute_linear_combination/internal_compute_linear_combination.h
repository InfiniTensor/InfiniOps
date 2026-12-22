#ifndef INFINI_OPS_TORCH_INTERNAL_COMPUTE_LINEAR_COMBINATION_H_
#define INFINI_OPS_TORCH_INTERNAL_COMPUTE_LINEAR_COMBINATION_H_

#include "base/internal_compute_linear_combination.h"

namespace infini::ops {

template <Device::Type kDev>
class Operator<internal::ComputeLinearCombination, kDev, 8>
    : public internal::ComputeLinearCombination {
 public:
  using internal::ComputeLinearCombination::ComputeLinearCombination;

  void operator()(const Tensor input, const Tensor coefficients,
                  Tensor out) const override;
};

}  // namespace infini::ops

#endif
