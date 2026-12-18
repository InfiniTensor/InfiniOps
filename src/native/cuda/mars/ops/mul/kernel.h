#ifndef INFINI_OPS_MARS_MUL_KERNEL_H_
#define INFINI_OPS_MARS_MUL_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/ops/mul/scalar.h"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/mul/scalar_provider.h"

namespace infini::ops {

template <>
class Operator<Mul, Device::Type::kMars>
    : public CudaScalarMulProvider<Runtime<Device::Type::kMars>,
                                   MarsScalarMul> {
 public:
  using CudaScalarMulProvider<Runtime<Device::Type::kMars>,
                              MarsScalarMul>::CudaScalarMulProvider;
};

}  // namespace infini::ops

#endif
