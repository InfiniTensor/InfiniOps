#ifndef INFINI_OPS_HYGON_SUM_KERNEL_H_
#define INFINI_OPS_HYGON_SUM_KERNEL_H_

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/sum/kernel.h"

namespace infini::ops {

template <>
class Operator<Sum, Device::Type::kHygon>
    : public CudaSum<Runtime<Device::Type::kHygon>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaSum<Runtime<Device::Type::kHygon>>::CudaSum;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HYGON_SUM_KERNEL_H_
