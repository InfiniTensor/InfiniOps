#ifndef INFINI_OPS_MARS_RECURRENT_GATED_DELTA_RULE_KERNEL_H_
#define INFINI_OPS_MARS_RECURRENT_GATED_DELTA_RULE_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/recurrent_gated_delta_rule/kernel.h"

namespace infini::ops {

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kMars>
    : public CudaRecurrentGatedDeltaRule<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaRecurrentGatedDeltaRule<
      Runtime<Device::Type::kMars>>::CudaRecurrentGatedDeltaRule;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_RECURRENT_GATED_DELTA_RULE_KERNEL_H_
