#ifndef INFINI_OPS_MARS_TANH_KERNEL_H_
#define INFINI_OPS_MARS_TANH_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/tanh/kernel.h"

namespace infini::ops {

template <>
class Operator<Tanh, Device::Type::kMars>
    : public CudaTanh<Runtime<Device::Type::kMars>> {
 public:
  using CudaTanh<Runtime<Device::Type::kMars>>::CudaTanh;
};

}  // namespace infini::ops

#endif
