#ifndef INFINI_OPS_MARS_GELU_TANH_AND_MUL_KERNEL_H_
#define INFINI_OPS_MARS_GELU_TANH_AND_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/gelu_tanh_and_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GeluTanhAndMul, Device::Type::kMars>
    : public CudaGeluTanhAndMul<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaGeluTanhAndMul<
      Runtime<Device::Type::kMars>>::CudaGeluTanhAndMul;
};

}  // namespace infini::ops

#endif
