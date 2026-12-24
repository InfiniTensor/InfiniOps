#ifndef INFINI_OPS_MARS_FUSED_GATED_DELTA_NET_GATING_KERNEL_H_
#define INFINI_OPS_MARS_FUSED_GATED_DELTA_NET_GATING_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/fused_gated_delta_net_gating/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kMars>
    : public CudaFusedGatedDeltaNetGating<Runtime<Device::Type::kMars>> {
 public:
  using CudaFusedGatedDeltaNetGating<
      Runtime<Device::Type::kMars>>::CudaFusedGatedDeltaNetGating;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_FUSED_GATED_DELTA_NET_GATING_KERNEL_H_
