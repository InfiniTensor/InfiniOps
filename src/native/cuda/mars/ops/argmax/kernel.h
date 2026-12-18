#ifndef INFINI_OPS_MARS_ARGMAX_KERNEL_H_
#define INFINI_OPS_MARS_ARGMAX_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/argmax/kernel.h"

namespace infini::ops {

template <>
class Operator<Argmax, Device::Type::kMars>
    : public CudaArgmax<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaArgmax<Runtime<Device::Type::kMars>>::CudaArgmax;
};

}  // namespace infini::ops

#endif
