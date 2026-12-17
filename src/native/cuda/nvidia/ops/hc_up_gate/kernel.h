#ifndef INFINI_OPS_NVIDIA_HC_UP_GATE_KERNEL_H_
#define INFINI_OPS_NVIDIA_HC_UP_GATE_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/hc_up_gate/kernel.h"

namespace infini::ops {

template <>
class Operator<HcUpGate, Device::Type::kNvidia>
    : public CudaHcUpGate<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaHcUpGate<Runtime<Device::Type::kNvidia>>::CudaHcUpGate;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops
#endif
