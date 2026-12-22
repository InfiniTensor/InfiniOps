#ifndef INFINI_OPS_NVIDIA_MATMUL_KERNEL_H_
#define INFINI_OPS_NVIDIA_MATMUL_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/matmul/kernel.h"

namespace infini::ops {

template <>
class Operator<Matmul, Device::Type::kNvidia>
    : public CudaMatmul<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaMatmul<Runtime<Device::Type::kNvidia>>::CudaMatmul;

  // The CUDA matmul is a single kernel launch with a host-side layout that is
  // fixed at construction, so replaying it from a device graph is safe.
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
