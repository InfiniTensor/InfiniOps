#ifndef INFINI_OPS_MARS_FUSED_QK_RMS_NORM_KERNEL_H_
#define INFINI_OPS_MARS_FUSED_QK_RMS_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/fused_qk_rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedQkRmsNorm, Device::Type::kMars>
    : public CudaFusedQkRmsNorm<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaFusedQkRmsNorm<Runtime<Device::Type::kMars>>::CudaFusedQkRmsNorm;
};

}  // namespace infini::ops

#endif
