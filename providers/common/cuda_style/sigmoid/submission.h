#pragma once

#include "../unary/submission.h"
#include "native/cuda/ops/sigmoid_infinilm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops::cuda_style {

struct SigmoidKernelPolicy {
  using BlockSizes = List<128, 256, 512, 1024>;
  static constexpr auto metadata_error = "CudaSigmoid metadata copy failed";
  static constexpr auto dispatch_name = "CudaSigmoid::operator()";

  template <Device::Type device, class Storage>
  __device__ Storage apply(Storage value) const {
    return SigmoidInfinilmValue<device>(value);
  }

  template <Device::Type device>
  static int block_size() {
    return std::min(RuntimeUtils<device>::GetOptimalBlockSize(), 1024);
  }

  template <Device::Type device, class Storage, int size, class Stream, class... Args>
  static void launch(dim3 grid, dim3 block, Stream stream, Args... args) {
    SigmoidInfinilmKernel<device, Storage, size><<<grid, block, 0, stream>>>(args...);
  }
};

template <class Backend>
using SigmoidSubmission = UnarySubmission<Backend, SigmoidKernelPolicy, AllFloatTypes, true>;

} // namespace infini::ops::cuda_style
