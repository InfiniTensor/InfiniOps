#ifndef INFINI_OPS_NVIDIA_CLAMP_KERNEL_H_
#define INFINI_OPS_NVIDIA_CLAMP_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/clamp/kernel.h"

namespace infini::ops {

template <>
class Operator<Clamp, Device::Type::kNvidia, 0>
    : public CudaClamp<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaClamp<Runtime<Device::Type::kNvidia>>::CudaClamp;
};

}  // namespace infini::ops

#endif
