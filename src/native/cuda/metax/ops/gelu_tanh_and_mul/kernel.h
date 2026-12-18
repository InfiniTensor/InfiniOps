#ifndef INFINI_OPS_METAX_GELU_TANH_AND_MUL_KERNEL_H_
#define INFINI_OPS_METAX_GELU_TANH_AND_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/gelu_tanh_and_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GeluTanhAndMul, Device::Type::kMetax>
    : public CudaGeluTanhAndMul<Runtime<Device::Type::kMetax>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaGeluTanhAndMul<
      Runtime<Device::Type::kMetax>>::CudaGeluTanhAndMul;
};

}  // namespace infini::ops

#endif
