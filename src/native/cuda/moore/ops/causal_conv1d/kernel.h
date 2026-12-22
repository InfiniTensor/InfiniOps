#ifndef INFINI_OPS_MOORE_CAUSAL_CONV1D_KERNEL_H_
#define INFINI_OPS_MOORE_CAUSAL_CONV1D_KERNEL_H_

#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/causal_conv1d/kernel.h"

namespace infini::ops {

template <>
class Operator<CausalConv1d, Device::Type::kMoore>
    : public CudaCausalConv1d<Runtime<Device::Type::kMoore>> {
 public:
  using CudaCausalConv1d<Runtime<Device::Type::kMoore>>::CudaCausalConv1d;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MOORE_CAUSAL_CONV1D_KERNEL_H_
