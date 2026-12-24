#ifndef INFINI_OPS_METAX_CLAMP_KERNEL_H_
#define INFINI_OPS_METAX_CLAMP_KERNEL_H_

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/clamp/kernel.h"

namespace infini::ops {

template <>
class Operator<Clamp, Device::Type::kMetax, 0>
    : public CudaClamp<Runtime<Device::Type::kMetax>> {
 public:
  using CudaClamp<Runtime<Device::Type::kMetax>>::CudaClamp;
};

}  // namespace infini::ops

#endif
