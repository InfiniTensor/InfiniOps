#pragma once

#include "../unary/submission.h"
#include "native/cuda/ops/silu/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops::cuda_style {

struct SiluKernelPolicy {
  using BlockSizes = AllCudaBlockSizes;
  static constexpr auto metadata_error = "CudaSilu metadata copy failed";
  static constexpr auto dispatch_name = "CudaSilu::operator()";

  template <Device::Type device, class Storage>
  __device__ Storage apply(Storage value) const {
    return silu_detail::Silu<device>(value);
  }

  template <Device::Type device>
  static int block_size() {
    return RuntimeUtils<device>::GetOptimalBlockSize();
  }

  template <Device::Type device, class Storage, int size, class Stream, class... Args>
  static void launch(dim3 grid, dim3 block, Stream stream, Args... args) {
    SiluKernel<device, Storage, size><<<grid, block, 0, stream>>>(args...);
  }
};

template <class Backend>
using SiluSubmission = UnarySubmission<Backend, SiluKernelPolicy, AllFloatTypes, true>;

} // namespace infini::ops::cuda_style
