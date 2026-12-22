#ifndef INFINI_OPS_METAX_FUSED_QK_RMS_NORM_KERNEL_H_
#define INFINI_OPS_METAX_FUSED_QK_RMS_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/fused_qk_rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<FusedQkRmsNorm, Device::Type::kMetax>
    : public CudaFusedQkRmsNorm<Runtime<Device::Type::kMetax>> {
 public:
  using CudaFusedQkRmsNorm<Runtime<Device::Type::kMetax>>::CudaFusedQkRmsNorm;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
