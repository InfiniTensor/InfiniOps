#ifndef INFINI_OPS_CUDA_TAKE_KERNEL_CUH_
#define INFINI_OPS_CUDA_TAKE_KERNEL_CUH_

#include <cstddef>
#include <cstdint>

#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <typename T, int kBlockSize>
__global__ void TakeKernel(const T* input, const std::int64_t* index, T* out,
                           std::int64_t input_count, std::size_t output_count) {
  const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (auto pos =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       pos < output_count; pos += step) {
    auto source = index[pos];
    if (source < -input_count || source >= input_count) {
      printf("Take index out of range\n");
      return;
    }
    if (source < 0) source += input_count;
    out[pos] = input[source];
  }
}

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_TAKE_KERNEL_CUH_
