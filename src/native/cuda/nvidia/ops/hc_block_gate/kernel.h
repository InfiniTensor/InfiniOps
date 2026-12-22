#ifndef INFINI_OPS_NVIDIA_HC_BLOCK_GATE_KERNEL_H_
#define INFINI_OPS_NVIDIA_HC_BLOCK_GATE_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/hc_block_gate/kernel.h"

namespace infini::ops {

template <>
class Operator<HcBlockGate, Device::Type::kNvidia>
    : public CudaHcBlockGate<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaHcBlockGate<Runtime<Device::Type::kNvidia>>::CudaHcBlockGate;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops
#endif
