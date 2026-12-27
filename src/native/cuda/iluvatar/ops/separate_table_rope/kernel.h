#pragma once

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/separate_table_rope/kernel.h"

namespace infini::ops {

template <>
class Operator<SeparateTableRope, Device::Type::kIluvatar>
    : public CudaSeparateTableRope<Runtime<Device::Type::kIluvatar>> {
 public:
  using CudaSeparateTableRope<
      Runtime<Device::Type::kIluvatar>>::CudaSeparateTableRope;
};

}  // namespace infini::ops
