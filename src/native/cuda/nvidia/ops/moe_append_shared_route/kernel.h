#ifndef INFINI_OPS_NVIDIA_MOE_APPEND_SHARED_ROUTE_KERNEL_H_
#define INFINI_OPS_NVIDIA_MOE_APPEND_SHARED_ROUTE_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/moe_append_shared_route/kernel.h"

namespace infini::ops {

template <>
class Operator<MoeAppendSharedRoute, Device::Type::kNvidia>
    : public CudaMoeAppendSharedRoute<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaMoeAppendSharedRoute<
      Runtime<Device::Type::kNvidia>>::CudaMoeAppendSharedRoute;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops
#endif
