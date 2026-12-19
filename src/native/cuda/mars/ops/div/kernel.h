#ifndef INFINI_OPS_MARS_DIV_KERNEL_H_
#define INFINI_OPS_MARS_DIV_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/div/kernel.h"

namespace infini::ops {

template <>
class Operator<Div, Device::Type::kMars>
    : public CudaDiv<Runtime<Device::Type::kMars>> {
 public:
  using CudaDiv<Runtime<Device::Type::kMars>>::CudaDiv;
};

}  // namespace infini::ops

#endif
