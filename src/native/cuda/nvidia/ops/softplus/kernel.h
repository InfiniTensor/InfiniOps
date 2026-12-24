#pragma once

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/softplus/kernel.h"

namespace infini::ops {

template <>
class Operator<Softplus, Device::Type::kNvidia, 0>
    : public CudaSoftplus<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaSoftplus<Runtime<Device::Type::kNvidia>>::CudaSoftplus;
};

}  // namespace infini::ops
