#ifndef INFINI_OPS_NVIDIA_GROUPED_RMS_NORM_KERNEL_H_
#define INFINI_OPS_NVIDIA_GROUPED_RMS_NORM_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/grouped_rms_norm/kernel.h"
namespace infini::ops {

template <>
class Operator<GroupedRmsNorm, Device::Type::kNvidia>
    : public CudaGroupedRmsNorm<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaGroupedRmsNorm<Runtime<Device::Type::kNvidia>>::CudaGroupedRmsNorm;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NVIDIA_GROUPED_RMS_NORM_KERNEL_H_
