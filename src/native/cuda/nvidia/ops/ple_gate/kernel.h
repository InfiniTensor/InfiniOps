#ifndef INFINI_OPS_NVIDIA_PLE_GATE_KERNEL_H_
#define INFINI_OPS_NVIDIA_PLE_GATE_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/ple_gate/kernel.h"

namespace infini::ops {

template <>
class Operator<PleGate, Device::Type::kNvidia>
    : public CudaPleGate<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaPleGate<Runtime<Device::Type::kNvidia>>::CudaPleGate;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops
#endif
