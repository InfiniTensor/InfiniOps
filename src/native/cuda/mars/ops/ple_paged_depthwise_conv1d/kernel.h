#ifndef INFINI_OPS_MARS_PLE_PAGED_DEPTHWISE_CONV1D_KERNEL_H_
#define INFINI_OPS_MARS_PLE_PAGED_DEPTHWISE_CONV1D_KERNEL_H_
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/ple_paged_depthwise_conv1d/kernel.h"
namespace infini::ops {
template <>
class Operator<PlePagedDepthwiseConv1d, Device::Type::kMars>
    : public CudaPlePagedDepthwiseConv1d<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaPlePagedDepthwiseConv1d<Runtime<Device::Type::kMars>>::CudaPlePagedDepthwiseConv1d;
};
}  // namespace infini::ops
#endif
