#ifndef INFINI_OPS_MARS_RMS_NORM_GATE_MUL_KERNEL_H_
#define INFINI_OPS_MARS_RMS_NORM_GATE_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/rms_norm_gate_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNormGateMul, Device::Type::kMars>
    : public CudaRmsNormGateMul<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaRmsNormGateMul<Runtime<Device::Type::kMars>>::CudaRmsNormGateMul;
};

}  // namespace infini::ops

#endif
