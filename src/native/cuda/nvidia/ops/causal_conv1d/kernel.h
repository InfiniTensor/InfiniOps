#pragma once
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/causal_conv1d/kernel.h"

namespace infini::ops {
struct NvidiaCausalConv1dPolicy {
  static constexpr bool kCaptureSafe = true;
  static constexpr unsigned kThreads = 128;
  static constexpr unsigned kMaxTiles = 128;
  static __device__ float Silu(float x) {
    return __fmul_rn(x, __frcp_rn(__fadd_rn(1.0f, __expf(-x))));
  }
};
template <>
class Operator<CausalConv1d, Device::Type::kNvidia>
    : public CudaCausalConv1d<Runtime<Device::Type::kNvidia>,
                              NvidiaCausalConv1dPolicy> {
 public:
  using CudaCausalConv1d<Runtime<Device::Type::kNvidia>,
                         NvidiaCausalConv1dPolicy>::CudaCausalConv1d;
};
}  // namespace infini::ops
