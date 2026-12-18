#ifndef INFINI_OPS_HYGON_GELU_TANH_AND_MUL_KERNEL_H_
#define INFINI_OPS_HYGON_GELU_TANH_AND_MUL_KERNEL_H_

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/gelu_tanh_and_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GeluTanhAndMul, Device::Type::kHygon>
    : public CudaGeluTanhAndMul<Runtime<Device::Type::kHygon>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaGeluTanhAndMul<
      Runtime<Device::Type::kHygon>>::CudaGeluTanhAndMul;
};

}  // namespace infini::ops

#endif
