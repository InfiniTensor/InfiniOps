#ifndef INFINI_OPS_ILUVATAR_CAST_KERNEL_H_
#define INFINI_OPS_ILUVATAR_CAST_KERNEL_H_

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/cast/kernel.h"

namespace infini::ops {

template <>
class Operator<Cast, Device::Type::kIluvatar>
    : public CudaCast<Runtime<Device::Type::kIluvatar>,
                      /*kStridedLayouts=*/true> {
 public:
  using CudaCast<Runtime<Device::Type::kIluvatar>, true>::CudaCast;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ILUVATAR_CAST_KERNEL_H_
