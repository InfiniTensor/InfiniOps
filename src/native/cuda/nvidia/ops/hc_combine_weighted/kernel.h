#ifndef INFINI_OPS_NVIDIA_HC_COMBINE_WEIGHTED_KERNEL_H_
#define INFINI_OPS_NVIDIA_HC_COMBINE_WEIGHTED_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/hc_combine_weighted/kernel.h"

namespace infini::ops {

template <>
class Operator<HcCombineWeighted, Device::Type::kNvidia>
    : public CudaHcCombineWeighted<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaHcCombineWeighted<
      Runtime<Device::Type::kNvidia>>::CudaHcCombineWeighted;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops
#endif
