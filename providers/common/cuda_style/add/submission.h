#pragma once

#include "../binary/submission.h"
#include "native/cuda/ops/add/kernel.cuh"

namespace infini::ops::cuda_style {

struct AddKernelPolicy {
  static constexpr auto metadata_error = "CudaAdd metadata copy failed";
  static constexpr auto dispatch_name = "CudaAdd::operator()";

  template <Device::Type device, class Storage>
  __device__ static Storage apply(Storage input, Storage other, double alpha) {
    return AddOp<device>{alpha}(input, other);
  }

  template <Device::Type device, class Storage, int size, class Stream, class... Args>
  static void launch(dim3 grid, dim3 block, Stream stream, Args... args) {
    AddKernel<device, Storage, size><<<grid, block, 0, stream>>>(args...);
  }
};

template <class Backend, class Metadata = LocalMetadata<CudaDeviceBuffer<Backend>>, bool Inline = false>
using AddSubmission = BinarySubmission<Backend, AddKernelPolicy, Metadata, Inline>;

} // namespace infini::ops::cuda_style
