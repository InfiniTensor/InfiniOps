#ifndef INFINI_OPS_HYGON_RELU_KERNEL_H_
#define INFINI_OPS_HYGON_RELU_KERNEL_H_

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/relu/kernel.h"
#if defined(INFINI_OPS_ENABLE_HYGON_PROFILING)
#include <infini/rt/profiling.h>
#endif

namespace infini::ops {

template <>
class Operator<Relu, Device::Type::kHygon>
    : public CudaRelu<Runtime<Device::Type::kHygon>> {
 public:
  using CudaRelu<Runtime<Device::Type::kHygon>>::CudaRelu;

#if defined(INFINI_OPS_ENABLE_HYGON_PROFILING)
  void operator()(const Tensor input, Tensor out) const override {
    namespace prof = ::infini::rt::profiling;
    prof::Span span(prof::Operation::kRelu, input.data(), stream_, output_size_);
    CudaRelu<Runtime<Device::Type::kHygon>>::operator()(input, out);
    span.SetStatus(0);
  }
#endif
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HYGON_RELU_KERNEL_H_
