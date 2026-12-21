#ifndef INFINI_OPS_MARS_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
#define INFINI_OPS_MARS_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/moe_align_block_size/kernel.h"

namespace infini::ops {

template <>
class Operator<MoeAlignBlockSize, Device::Type::kMars, 0>
    : public CudaMoeAlignBlockSize<Runtime<Device::Type::kMars>> {
 public:
  using CudaMoeAlignBlockSize<
      Runtime<Device::Type::kMars>>::CudaMoeAlignBlockSize;
};

}  // namespace infini::ops

#endif
