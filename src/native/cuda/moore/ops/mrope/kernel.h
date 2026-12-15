#pragma once

#include <musa_runtime.h>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/mrope/kernel.h"

namespace infini::ops {
template <>
class Operator<Mrope, Device::Type::kMoore>
    : public CudaMrope<Runtime<Device::Type::kMoore>> {
 public:
  using CudaMrope<Runtime<Device::Type::kMoore>>::CudaMrope;
};
}  // namespace infini::ops
