#ifndef INFINI_OPS_MARS_MATMUL_KERNEL_H_
#define INFINI_OPS_MARS_MATMUL_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/matmul/kernel.h"

namespace infini::ops {

template <>
class Operator<Matmul, Device::Type::kMars>
    : public CudaMatmul<Runtime<Device::Type::kMars>> {
 public:
  using CudaMatmul<Runtime<Device::Type::kMars>>::CudaMatmul;
};

}  // namespace infini::ops

#endif
