#ifndef INFINI_OPS_MARS_HC_COMBINE_WEIGHTED_KERNEL_H_
#define INFINI_OPS_MARS_HC_COMBINE_WEIGHTED_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/hc_combine_weighted/kernel.h"

namespace infini::ops {

template <>
class Operator<HcCombineWeighted, Device::Type::kMars>
    : public CudaHcCombineWeighted<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaHcCombineWeighted<
      Runtime<Device::Type::kMars>>::CudaHcCombineWeighted;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_HC_COMBINE_WEIGHTED_KERNEL_H_
