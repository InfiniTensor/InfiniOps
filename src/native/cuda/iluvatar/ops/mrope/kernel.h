#pragma once

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/mrope/kernel.h"

namespace infini::ops {

template <>
class Operator<Mrope, Device::Type::kIluvatar>
    : public CudaMrope<Runtime<Device::Type::kIluvatar>> {
 public:
  using CudaMrope<Runtime<Device::Type::kIluvatar>>::CudaMrope;
};

}  // namespace infini::ops
