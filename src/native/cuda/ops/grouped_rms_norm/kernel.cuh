#ifndef INFINI_OPS_CUDA_GROUPED_RMS_NORM_KERNEL_CUH_
#define INFINI_OPS_CUDA_GROUPED_RMS_NORM_KERNEL_CUH_

#include <cuda_runtime_api.h>

#include <cstdint>

namespace infini::ops {

template <typename T, int kBlockSize>
__global__ void GroupedRmsNormKernel(T* __restrict__ out,
                                     const T* __restrict__ input,
                                     const T* __restrict__ weight,
                                     const size_t output_size,
                                     const size_t normalized_size,
                                     const size_t group_size, const float eps) {
  // Each block handles one group of group_size elements.
  // Grid: (num_rows * num_groups_per_row) blocks.
  const size_t block_id =
      blockIdx.x + static_cast<size_t>(gridDim.x) * blockIdx.y;
  const size_t num_groups_total = output_size / group_size;
  if (block_id >= num_groups_total) return;

  const size_t group_offset = block_id * group_size;
  const size_t row = group_offset / normalized_size;
  const size_t group_in_row = (group_offset % normalized_size) / group_size;
  // Weight is a single normalized-dimension vector shared by every row;
  // only the group within that vector selects its slice.
  const size_t weight_offset = group_in_row * group_size;

  // Compute sum of squares for this group using shared memory reduction.
  __shared__ float s_sum[kBlockSize];
  __shared__ float s_inv_rms;

  float local_sum = 0.0f;
  for (size_t i = threadIdx.x; i < group_size; i += kBlockSize) {
    const float v = static_cast<float>(input[group_offset + i]);
    local_sum += v * v;
  }

  // Warp-level reduction
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
  }

  if (threadIdx.x % 32 == 0) {
    s_sum[threadIdx.x / 32] = local_sum;
  }
  __syncthreads();

  // The whole first warp must enter the shuffle; a partially participating
  // full-mask shuffle is undefined and can hang the GPU.
  if (threadIdx.x < 32) {
    const int warp_count = kBlockSize / 32;
    float warp_sum = threadIdx.x < warp_count ? s_sum[threadIdx.x] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      warp_sum += __shfl_down_sync(0xffffffff, warp_sum, offset);
    }
    if (threadIdx.x == 0) {
      const float mean = warp_sum / static_cast<float>(group_size);
      s_inv_rms = rsqrtf(mean + eps);
    }
  }
  __syncthreads();

  // Write output
  const float inv_rms = s_inv_rms;
  for (size_t i = threadIdx.x; i < group_size; i += kBlockSize) {
    const size_t idx = group_offset + i;
    const float v = static_cast<float>(input[idx]);
    const float w = static_cast<float>(weight[weight_offset + i]);
    out[idx] = static_cast<T>(v * inv_rms * w);
  }
}

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_GROUPED_RMS_NORM_KERNEL_CUH_
