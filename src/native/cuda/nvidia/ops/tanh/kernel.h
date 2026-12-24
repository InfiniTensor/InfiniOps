#pragma once

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/tanh/kernel.h"

namespace infini::ops {

template <>
class Operator<Tanh, Device::Type::kNvidia, 0>
    : public CudaTanh<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaTanh<Runtime<Device::Type::kNvidia>>::CudaTanh;
};

}  // namespace infini::ops
