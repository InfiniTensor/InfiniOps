#ifndef INFINI_OPS_MARS_HC_COMBINE_WEIGHTED_RMS_NORM_KERNEL_H_
#define INFINI_OPS_MARS_HC_COMBINE_WEIGHTED_RMS_NORM_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/hc_combine_weighted_rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<HcCombineWeightedRmsNorm, Device::Type::kMars>
    : public CudaHcCombineWeightedRmsNorm<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaHcCombineWeightedRmsNorm<
      Runtime<Device::Type::kMars>>::CudaHcCombineWeightedRmsNorm;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_HC_COMBINE_WEIGHTED_RMS_NORM_KERNEL_H_
