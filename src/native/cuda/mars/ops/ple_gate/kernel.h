#ifndef INFINI_OPS_MARS_PLE_GATE_KERNEL_H_
#define INFINI_OPS_MARS_PLE_GATE_KERNEL_H_
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/ple_gate/kernel.h"
namespace infini::ops {
template <>
class Operator<PleGate, Device::Type::kMars>
    : public CudaPleGate<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaPleGate<Runtime<Device::Type::kMars>>::CudaPleGate;
};
}  // namespace infini::ops
#endif
