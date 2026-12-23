#ifndef INFINI_OPS_METAX_MOE_FUSED_DENSE_GELU_KERNEL_H_
#define INFINI_OPS_METAX_MOE_FUSED_DENSE_GELU_KERNEL_H_

#include <utility>

#include "native/cuda/blas.h"
#include "native/cuda/metax/blas.h"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/moe_fused_dense_gelu/kernel.h"

namespace infini::ops {

template <>
class Operator<MoeFusedDenseGelu, Device::Type::kMetax>
    : public CudaMoeFusedDenseGelu<Blas<Device::Type::kMetax>> {
 public:
  bool capture_safe() const override { return this->use_decode_fast_path(); }

  using CudaMoeFusedDenseGelu<
      Blas<Device::Type::kMetax>>::CudaMoeFusedDenseGelu;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_MOE_FUSED_DENSE_GELU_KERNEL_H_
