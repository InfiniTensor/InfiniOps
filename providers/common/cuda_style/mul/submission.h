#pragma once

#include "../binary/submission.h"
#include "native/cuda/ops/mul/kernel.cuh"

namespace infini::ops::cuda_style {

struct MulKernelPolicy {
  static constexpr auto metadata_error = "CudaMul metadata copy failed";
  static constexpr auto dispatch_name = "CudaMul::operator()";

  template <Device::Type device, class Storage>
  __device__ static Storage apply(Storage input, Storage other) {
    return MulOp<device>{}(input, other);
  }

  template <Device::Type device, class Storage, int size, class Stream, class... Args>
  static void launch(dim3 grid, dim3 block, Stream stream, Args... args) {
    MulKernel<device, Storage, size><<<grid, block, 0, stream>>>(args...);
  }
};

template <class Backend>
using MulSubmission = BinarySubmission<Backend, MulKernelPolicy>;

} // namespace infini::ops::cuda_style
