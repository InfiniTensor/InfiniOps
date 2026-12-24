#pragma once

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/masked_fill/kernel.h"

namespace infini::ops {

template <>
class Operator<MaskedFill, Device::Type::kNvidia, 0>
    : public CudaMaskedFill<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaMaskedFill<Runtime<Device::Type::kNvidia>>::CudaMaskedFill;
};

}  // namespace infini::ops
