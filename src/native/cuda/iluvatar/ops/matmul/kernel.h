#ifndef INFINI_OPS_ILUVATAR_MATMUL_KERNEL_H_
#define INFINI_OPS_ILUVATAR_MATMUL_KERNEL_H_

#include <utility>

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/matmul/kernel.h"

namespace infini::ops {

template <>
class Operator<Matmul, Device::Type::kIluvatar>
    : public CudaMatmul<Runtime<Device::Type::kIluvatar>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaMatmul<Runtime<Device::Type::kIluvatar>>::CudaMatmul;
};

}  // namespace infini::ops

#endif
