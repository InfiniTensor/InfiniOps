#ifndef INFINI_OPS_MARS_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_MARS_LAYER_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/layer_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kMars>
    : public CudaLayerNorm<Runtime<Device::Type::kMars>> {
 public:
  using CudaLayerNorm<Runtime<Device::Type::kMars>>::CudaLayerNorm;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_LAYER_NORM_KERNEL_H_
