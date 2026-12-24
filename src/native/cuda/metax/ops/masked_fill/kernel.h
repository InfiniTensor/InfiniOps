#pragma once

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/masked_fill/kernel.h"

namespace infini::ops {

template <>
class Operator<MaskedFill, Device::Type::kMetax, 0>
    : public CudaMaskedFill<Runtime<Device::Type::kMetax>> {
 public:
  using CudaMaskedFill<Runtime<Device::Type::kMetax>>::CudaMaskedFill;
};

}  // namespace infini::ops
