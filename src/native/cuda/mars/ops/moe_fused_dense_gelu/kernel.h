#ifndef INFINI_OPS_MARS_MOE_FUSED_DENSE_GELU_KERNEL_H_
#define INFINI_OPS_MARS_MOE_FUSED_DENSE_GELU_KERNEL_H_

#include <utility>

#include "native/cuda/blas.h"
#include "native/cuda/mars/blas.h"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/moe_fused_dense_gelu/kernel.h"

namespace infini::ops {

template <>
class Operator<MoeFusedDenseGelu, Device::Type::kMars>
    : public CudaMoeFusedDenseGelu<Blas<Device::Type::kMars>> {
 public:
  bool capture_safe() const override {
    return metadata_[1].size(0) <= 2 && !bias1_.has_value() &&
           !bias2_.has_value() && metadata_[1].dtype() == DataType::kBFloat16;
  }

  using CudaMoeFusedDenseGelu<Blas<Device::Type::kMars>>::CudaMoeFusedDenseGelu;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_MOE_FUSED_DENSE_GELU_KERNEL_H_
