#ifndef INFINI_OPS_ILUVATAR_MOE_FUSED_DENSE_KERNEL_H_
#define INFINI_OPS_ILUVATAR_MOE_FUSED_DENSE_KERNEL_H_

#include <utility>

#include "native/cuda/blas.h"
#include "native/cuda/iluvatar/blas.h"
#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/moe_fused_dense/kernel.h"

namespace infini::ops {

template <>
class Operator<MoeFusedDense, Device::Type::kIluvatar>
    : public CudaMoeFusedDense<Blas<Device::Type::kIluvatar>> {
 public:
  using CudaMoeFusedDense<Blas<Device::Type::kIluvatar>>::CudaMoeFusedDense;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ILUVATAR_MOE_FUSED_DENSE_KERNEL_H_
