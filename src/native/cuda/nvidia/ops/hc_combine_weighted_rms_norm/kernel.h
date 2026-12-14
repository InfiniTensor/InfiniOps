#ifndef INFINI_OPS_NVIDIA_HC_COMBINE_WEIGHTED_RMS_NORM_KERNEL_H_
#define INFINI_OPS_NVIDIA_HC_COMBINE_WEIGHTED_RMS_NORM_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/hc_combine_weighted_rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<HcCombineWeightedRmsNorm, Device::Type::kNvidia>
    : public CudaHcCombineWeightedRmsNorm<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaHcCombineWeightedRmsNorm<
      Runtime<Device::Type::kNvidia>>::CudaHcCombineWeightedRmsNorm;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops
#endif
