#ifndef INFINI_OPS_ILUVATAR_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
#define INFINI_OPS_ILUVATAR_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_

#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/moe_align_block_size/kernel.h"

namespace infini::ops {

template <>
class Operator<MoeAlignBlockSize, Device::Type::kIluvatar, 0>
    : public CudaMoeAlignBlockSize<Runtime<Device::Type::kIluvatar>> {
 public:
  using CudaMoeAlignBlockSize<
      Runtime<Device::Type::kIluvatar>>::CudaMoeAlignBlockSize;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ILUVATAR_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
