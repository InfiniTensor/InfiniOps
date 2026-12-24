#ifndef INFINI_OPS_MARS_MOE_APPEND_SHARED_ROUTE_KERNEL_H_
#define INFINI_OPS_MARS_MOE_APPEND_SHARED_ROUTE_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/moe_append_shared_route/kernel.h"

namespace infini::ops {

template <>
class Operator<MoeAppendSharedRoute, Device::Type::kMars>
    : public CudaMoeAppendSharedRoute<Runtime<Device::Type::kMars>> {
 public:
  using CudaMoeAppendSharedRoute<
      Runtime<Device::Type::kMars>>::CudaMoeAppendSharedRoute;
};

}  // namespace infini::ops

#endif
