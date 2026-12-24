#ifndef INFINI_OPS_MARS_PLE_HISTORY_UPDATE_KERNEL_H_
#define INFINI_OPS_MARS_PLE_HISTORY_UPDATE_KERNEL_H_
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/ple_history_update/kernel.h"
namespace infini::ops {
template <>
class Operator<PleHistoryUpdate, Device::Type::kMars>
    : public CudaPleHistoryUpdate<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaPleHistoryUpdate<Runtime<Device::Type::kMars>>::CudaPleHistoryUpdate;
};
}  // namespace infini::ops
#endif
