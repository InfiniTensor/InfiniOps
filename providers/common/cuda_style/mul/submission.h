#pragma once

#include "../binary/submission.h"
#include "native/cuda/ops/mul/kernel.cuh"

namespace infini::ops::cuda_style {

struct MulKernelPolicy {
  static constexpr auto metadata_error = "CudaMul metadata copy failed";
  static constexpr auto dispatch_name = "CudaMul::operator()";

  template <Device::Type device, class Storage, int size, class Stream, class... Args>
  static void launch(dim3 grid, dim3 block, Stream stream, Args... args) {
    MulKernel<device, Storage, size><<<grid, block, 0, stream>>>(args...);
  }
};

template <class Backend, class Metadata = LocalMetadata<CudaDeviceBuffer<Backend>>>
using MulSubmission = BinarySubmission<Backend, MulKernelPolicy, Metadata>;

} // namespace infini::ops::cuda_style
