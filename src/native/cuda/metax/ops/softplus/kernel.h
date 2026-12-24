#pragma once

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/softplus/kernel.h"

namespace infini::ops {

template <>
class Operator<Softplus, Device::Type::kMetax, 0>
    : public CudaSoftplus<Runtime<Device::Type::kMetax>> {
 public:
  using CudaSoftplus<Runtime<Device::Type::kMetax>>::CudaSoftplus;
};

}  // namespace infini::ops
