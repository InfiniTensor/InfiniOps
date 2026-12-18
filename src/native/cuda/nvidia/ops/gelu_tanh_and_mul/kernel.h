#ifndef INFINI_OPS_NVIDIA_GELU_TANH_AND_MUL_KERNEL_H_
#define INFINI_OPS_NVIDIA_GELU_TANH_AND_MUL_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/gelu_tanh_and_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GeluTanhAndMul, Device::Type::kNvidia>
    : public CudaGeluTanhAndMul<Runtime<Device::Type::kNvidia>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaGeluTanhAndMul<
      Runtime<Device::Type::kNvidia>>::CudaGeluTanhAndMul;
};

}  // namespace infini::ops

#endif
