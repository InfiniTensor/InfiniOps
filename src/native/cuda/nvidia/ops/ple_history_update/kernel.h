#ifndef INFINI_OPS_NVIDIA_PLE_HISTORY_UPDATE_KERNEL_H_
#define INFINI_OPS_NVIDIA_PLE_HISTORY_UPDATE_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/ple_history_update/kernel.h"

namespace infini::ops {

template <>
class Operator<PleHistoryUpdate, Device::Type::kNvidia>
    : public CudaPleHistoryUpdate<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaPleHistoryUpdate<
      Runtime<Device::Type::kNvidia>>::CudaPleHistoryUpdate;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops
#endif
