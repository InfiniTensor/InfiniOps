#pragma once

#include "../unary/submission.h"
#include "native/cuda/ops/gelu_infinilm/kernel.cuh"
#include "native/cuda/ops/gelutanh_infinilm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops::cuda_style {

struct GeluKernelPolicy {
  using BlockSizes = List<128, 256, 512, 1024>;
  static constexpr auto metadata_error = "CudaGelu metadata copy failed";
  static constexpr auto dispatch_name = "CudaGelu::operator()";

  bool tanh_approximation;

  template <Device::Type device, class Storage>
  __device__ Storage apply(Storage value) const {
    return tanh_approximation ? GeluTanhApprox<device>(value) : GeluInfinilmExact<device>(value);
  }

  template <Device::Type device>
  static int block_size() {
    return std::min(RuntimeUtils<device>::GetOptimalBlockSize(), 1024);
  }

  template <Device::Type device, class Storage, int size, class Stream, class... Args>
  void launch(dim3 grid, dim3 block, Stream stream, Args... args) const {
    if (tanh_approximation)
      GelutanhInfinilmKernel<device, Storage, size><<<grid, block, 0, stream>>>(args...);
    else
      GeluInfinilmKernel<device, Storage, size><<<grid, block, 0, stream>>>(args...);
  }
};

template <class Backend, bool Inline = false>
using GeluSubmission = UnarySubmission<Backend, GeluKernelPolicy, AllFloatTypes, Inline>;

} // namespace infini::ops::cuda_style
