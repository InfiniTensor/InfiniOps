#ifndef INFINI_OPS_NVIDIA_MOE_ALIGN_BLOCK_SIZE_KERNEL_CUH_
#define INFINI_OPS_NVIDIA_MOE_ALIGN_BLOCK_SIZE_KERNEL_CUH_

#include <cstddef>
#include <cstdint>

namespace infini::ops {
namespace moe_align_block_size_detail {

__device__ __forceinline__ int32_t MapExpertId(int32_t expert_id,
                                               const int32_t* expert_map,
                                               int32_t num_experts,
                                               int32_t map_size) {
  if (expert_id < 0 || expert_id >= (expert_map ? map_size : num_experts)) {
    return -1;
  }
  if (expert_map != nullptr) {
    expert_id = expert_map[expert_id];
  }

  return expert_id >= 0 && expert_id < num_experts ? expert_id : -1;
}

// One block per call. Every stage is block-parallel: counting, the block
// rounding, an exclusive scan over contiguous per-thread expert chunks, the
// per-block expert ids and the token placement. Only the order of tokens
// inside one expert differs from the serial reference, which no consumer
// observes because each (token, k) pair is placed exactly once.
__global__ void MoeAlignBlockSizeKernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ experts_ids,
    int32_t* __restrict__ num_tokens_post_pad, size_t numel,
    int32_t num_experts, int32_t block_size, size_t sorted_token_ids_size,
    size_t experts_ids_size, int32_t map_size) {
  extern __shared__ int32_t shared[];
  int32_t* offsets = shared;                        // count, then block start
  int32_t* cursors = shared + num_experts;          // running write position
  int32_t* chunk_total = shared + 2 * num_experts;  // one per thread
  const int32_t threads = static_cast<int32_t>(blockDim.x);

  for (size_t i = threadIdx.x; i < sorted_token_ids_size; i += blockDim.x) {
    sorted_token_ids[i] = static_cast<int32_t>(numel);
  }
  for (size_t i = threadIdx.x; i < experts_ids_size; i += blockDim.x) {
    experts_ids[i] = -1;
  }
  for (int32_t e = static_cast<int32_t>(threadIdx.x); e < num_experts;
       e += threads) {
    offsets[e] = 0;
  }
  if (threadIdx.x == 0) {
    *num_tokens_post_pad = 0;
  }
  __syncthreads();

  for (size_t i = threadIdx.x; i < numel; i += blockDim.x) {
    const auto expert_id =
        MapExpertId(topk_ids[i], expert_map, num_experts, map_size);
    if (expert_id >= 0) {
      atomicAdd(&offsets[expert_id], 1);
    }
  }
  __syncthreads();

  for (int32_t e = static_cast<int32_t>(threadIdx.x); e < num_experts;
       e += threads) {
    offsets[e] = (offsets[e] + block_size - 1) / block_size * block_size;
  }
  __syncthreads();

  // Inclusive scan of each thread's contiguous chunk of experts.
  const int32_t chunk = (num_experts + threads - 1) / threads;
  const int32_t begin =
      min(static_cast<int32_t>(threadIdx.x) * chunk, num_experts);
  const int32_t end = min(begin + chunk, num_experts);
  int32_t local = 0;
  for (int32_t e = begin; e < end; ++e) local += offsets[e];
  chunk_total[threadIdx.x] = local;
  __syncthreads();
  for (int32_t stride = 1; stride < threads; stride <<= 1) {
    const int32_t add = static_cast<int32_t>(threadIdx.x) >= stride
                            ? chunk_total[threadIdx.x - stride]
                            : 0;
    __syncthreads();
    chunk_total[threadIdx.x] += add;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *num_tokens_post_pad = chunk_total[threads - 1];
  }
  int32_t running = threadIdx.x == 0 ? 0 : chunk_total[threadIdx.x - 1];
  for (int32_t e = begin; e < end; ++e) {
    const int32_t padded = offsets[e];
    offsets[e] = running;
    cursors[e] = running;
    for (int32_t i = running; i < running + padded; i += block_size) {
      experts_ids[i / block_size] = e;
    }
    running += padded;
  }
  __syncthreads();

  for (size_t i = threadIdx.x; i < numel; i += blockDim.x) {
    const auto expert_id =
        MapExpertId(topk_ids[i], expert_map, num_experts, map_size);
    if (expert_id >= 0) {
      const int32_t position = atomicAdd(&cursors[expert_id], 1);
      sorted_token_ids[position] = static_cast<int32_t>(i);
    }
  }
}

}  // namespace moe_align_block_size_detail
}  // namespace infini::ops

#endif  // INFINI_OPS_NVIDIA_MOE_ALIGN_BLOCK_SIZE_KERNEL_CUH_
