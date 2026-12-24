#ifndef INFINI_OPS_MARS_GROUPED_RMS_NORM_KERNEL_H_
#define INFINI_OPS_MARS_GROUPED_RMS_NORM_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/grouped_rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<GroupedRmsNorm, Device::Type::kMars>
    : public CudaGroupedRmsNorm<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaGroupedRmsNorm<Runtime<Device::Type::kMars>>::CudaGroupedRmsNorm;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_GROUPED_RMS_NORM_KERNEL_H_
