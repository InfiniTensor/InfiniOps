#ifndef INFINI_OPS_NVIDIA_RMS_NORM_GATE_MUL_KERNEL_H_
#define INFINI_OPS_NVIDIA_RMS_NORM_GATE_MUL_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/rms_norm_gate_mul/kernel.h"
namespace infini::ops {

template <>
class Operator<RmsNormGateMul, Device::Type::kNvidia>
    : public CudaRmsNormGateMul<Runtime<Device::Type::kNvidia>, true> {
 public:
  using CudaRmsNormGateMul<Runtime<Device::Type::kNvidia>,
                           true>::CudaRmsNormGateMul;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NVIDIA_RMS_NORM_GATE_MUL_KERNEL_H_
