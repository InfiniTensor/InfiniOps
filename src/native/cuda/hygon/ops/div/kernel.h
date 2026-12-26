#pragma once

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/div/kernel.h"

namespace infini::ops {

template <>
class Operator<Div, Device::Type::kHygon>
    : public CudaDiv<Runtime<Device::Type::kHygon>> {
 public:
  using CudaDiv<Runtime<Device::Type::kHygon>>::CudaDiv;
};

}  // namespace infini::ops
