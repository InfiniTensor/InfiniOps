#ifndef INFINI_OPS_MARS_HC_UP_GATE_KERNEL_H_
#define INFINI_OPS_MARS_HC_UP_GATE_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/hc_up_gate/kernel.h"

namespace infini::ops {

template <>
class Operator<HcUpGate, Device::Type::kMars>
    : public CudaHcUpGate<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaHcUpGate<Runtime<Device::Type::kMars>>::CudaHcUpGate;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_HC_UP_GATE_KERNEL_H_
