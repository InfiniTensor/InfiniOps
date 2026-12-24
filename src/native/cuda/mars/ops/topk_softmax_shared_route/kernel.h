#ifndef INFINI_OPS_MARS_TOPK_SOFTMAX_SHARED_ROUTE_KERNEL_H_
#define INFINI_OPS_MARS_TOPK_SOFTMAX_SHARED_ROUTE_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/topk_softmax_shared_route/kernel.h"

namespace infini::ops {

template <>
class Operator<TopkSoftmaxSharedRoute, Device::Type::kMars>
    : public CudaTopkSoftmaxSharedRoute<Runtime<Device::Type::kMars>,
                                        hcGetLastError> {
 public:
  bool capture_safe() const override { return true; }
  using CudaTopkSoftmaxSharedRoute<Runtime<Device::Type::kMars>,
                                   hcGetLastError>::CudaTopkSoftmaxSharedRoute;
};

}  // namespace infini::ops

#endif
