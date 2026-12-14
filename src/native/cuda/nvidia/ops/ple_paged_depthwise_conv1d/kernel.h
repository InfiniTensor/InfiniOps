#ifndef INFINI_OPS_NVIDIA_PLE_PAGED_DEPTHWISE_CONV1D_KERNEL_H_
#define INFINI_OPS_NVIDIA_PLE_PAGED_DEPTHWISE_CONV1D_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/ple_paged_depthwise_conv1d/kernel.h"

namespace infini::ops {

template <>
class Operator<PlePagedDepthwiseConv1d, Device::Type::kNvidia>
    : public CudaPlePagedDepthwiseConv1d<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaPlePagedDepthwiseConv1d<
      Runtime<Device::Type::kNvidia>>::CudaPlePagedDepthwiseConv1d;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops
#endif
