#ifndef INFINI_OPS_MARS_CAUSAL_CONV1D_KERNEL_H_
#define INFINI_OPS_MARS_CAUSAL_CONV1D_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/causal_conv1d/kernel.h"

namespace infini::ops {

struct MarsCausalConv1dPolicy {
  static constexpr bool kCaptureSafe = true;
  static constexpr unsigned kThreads = 128;
  static constexpr unsigned kMaxTiles = 128;
  static __device__ float Silu(float x) { return x / (1.0f + expf(-x)); }
};

template <>
class Operator<CausalConv1d, Device::Type::kMars>
    : public CudaCausalConv1d<Runtime<Device::Type::kMars>,
                              MarsCausalConv1dPolicy> {
 public:
  using CudaCausalConv1d<Runtime<Device::Type::kMars>,
                         MarsCausalConv1dPolicy>::CudaCausalConv1d;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_CAUSAL_CONV1D_KERNEL_H_
