#ifndef INFINI_OPS_NVIDIA_TOPK_SOFTMAX_SHARED_ROUTE_KERNEL_H_
#define INFINI_OPS_NVIDIA_TOPK_SOFTMAX_SHARED_ROUTE_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/topk_softmax_shared_route/kernel.h"

namespace infini::ops {

template <>
class Operator<TopkSoftmaxSharedRoute, Device::Type::kNvidia>
    : public CudaTopkSoftmaxSharedRoute<Runtime<Device::Type::kNvidia>,
                                        cudaGetLastError> {
 public:
  using CudaTopkSoftmaxSharedRoute<
      Runtime<Device::Type::kNvidia>,
      cudaGetLastError>::CudaTopkSoftmaxSharedRoute;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops
#endif
