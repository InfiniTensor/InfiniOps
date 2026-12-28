#pragma once

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/mul/kernel.h"

namespace infini::ops {

template <>
class Operator<Mul, Device::Type::kHygon>
    : public CudaMul<Runtime<Device::Type::kHygon>> {
 public:
  using CudaMul<Runtime<Device::Type::kHygon>>::CudaMul;

  // Shape and stride buffers are prepared by the constructor, before capture.
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops
