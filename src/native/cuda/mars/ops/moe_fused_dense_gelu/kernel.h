#ifndef INFINI_OPS_MARS_MOE_FUSED_DENSE_GELU_KERNEL_H_
#define INFINI_OPS_MARS_MOE_FUSED_DENSE_GELU_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/moe_fused_dense_gelu/kernel.h"

namespace infini::ops {

template <>
class Operator<MoeFusedDenseGelu, Device::Type::kMars>
    : public CudaMoeFusedDenseGelu<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaMoeFusedDenseGelu<
      Runtime<Device::Type::kMars>>::CudaMoeFusedDenseGelu;
};

}  // namespace infini::ops

#endif
