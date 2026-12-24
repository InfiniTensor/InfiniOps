#ifndef INFINI_OPS_CUDA_MOE_ALIGN_BLOCK_SIZE_KERNEL_CUH_
#define INFINI_OPS_CUDA_MOE_ALIGN_BLOCK_SIZE_KERNEL_CUH_

#include <cstddef>
#include <cstdint>

#include "data_type.h"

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

template <Device::Type kDevice>
__global__ void MoeAlignBlockSizeKernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ experts_ids,
    int32_t* __restrict__ num_tokens_post_pad, size_t numel,
    int32_t num_experts, int32_t block_size, size_t sorted_token_ids_size,
    size_t experts_ids_size, int32_t map_size) {
  extern __shared__ int32_t expert_offsets[];

  for (size_t i = threadIdx.x; i < sorted_token_ids_size; i += blockDim.x) {
    sorted_token_ids[i] = static_cast<int32_t>(numel);
  }
  for (size_t i = threadIdx.x; i < experts_ids_size; i += blockDim.x) {
    experts_ids[i] = -1;
  }
  for (int32_t i = threadIdx.x; i < num_experts; i += blockDim.x) {
    expert_offsets[i] = 0;
  }
  if (threadIdx.x == 0) {
    *num_tokens_post_pad = 0;
  }
  __syncthreads();

  for (size_t i = threadIdx.x; i < numel; i += blockDim.x) {
    const auto expert_id =
        MapExpertId(topk_ids[i], expert_map, num_experts, map_size);
    if (expert_id >= 0) {
      atomicAdd(&expert_offsets[expert_id], 1);
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    int32_t token_offset = 0;
    for (int32_t expert_id = 0; expert_id < num_experts; ++expert_id) {
      const int32_t count = expert_offsets[expert_id];
      expert_offsets[expert_id] = token_offset;
      const int32_t padded_count =
          (count + block_size - 1) / block_size * block_size;
      for (int32_t i = 0; i < padded_count; i += block_size) {
        experts_ids[(token_offset + i) / block_size] = expert_id;
      }
      token_offset += padded_count;
    }
    *num_tokens_post_pad = token_offset;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    for (size_t i = 0; i < numel; ++i) {
      const auto expert_id =
          MapExpertId(topk_ids[i], expert_map, num_experts, map_size);
      if (expert_id >= 0) {
        sorted_token_ids[expert_offsets[expert_id]++] = static_cast<int32_t>(i);
      }
    }
  }
}

// Bit-exact, order-preserving parallel MoE block alignment for
// `1 <= num_experts <= 256` and `numel <= 65535`. Splits `topk_ids` into
// `kChunks` contiguous slices (128 chunks when E <= 128, 64 chunks when
// 128 < E <= 256), histograms and scatters each slice independently with zero
// atomics, and runs a parallel per-expert chunk prefix sum so every expert
// bucket preserves exact ascending token order while eliminating the serial
// O(numel) single-thread bottleneck (~35x-80x faster on prefill).
template <Device::Type kDevice, int32_t kChunks>
__global__ void MoeAlignBlockSizeChunkParallelKernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ experts_ids,
    int32_t* __restrict__ num_tokens_post_pad, size_t numel,
    int32_t num_experts, int32_t block_size, size_t sorted_token_ids_size,
    size_t experts_ids_size, int32_t map_size, int32_t count_stride) {
  extern __shared__ uint8_t smem_raw[];
  int32_t* s_expert_base = reinterpret_cast<int32_t*>(smem_raw);
  const size_t base_bytes =
      ((static_cast<size_t>(num_experts + 1) * sizeof(int32_t) + 15u) & ~15u);
  uint16_t* s_chunk_counts = reinterpret_cast<uint16_t*>(smem_raw + base_bytes);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t pad_val = static_cast<int32_t>(numel);

  // Phase 0: parallel initialization of outputs and shared chunk histograms.
  for (size_t i = static_cast<size_t>(tid); i < sorted_token_ids_size;
       i += static_cast<size_t>(blockDim.x)) {
    sorted_token_ids[i] = pad_val;
  }
  for (size_t i = static_cast<size_t>(tid); i < experts_ids_size;
       i += static_cast<size_t>(blockDim.x)) {
    experts_ids[i] = -1;
  }
  const int32_t total_u16 = kChunks * count_stride;
  uint32_t* s_counts_u32 = reinterpret_cast<uint32_t*>(s_chunk_counts);
  const int32_t total_u32 = total_u16 >> 1;
  for (int32_t i = tid; i < total_u32; i += static_cast<int32_t>(blockDim.x)) {
    s_counts_u32[i] = 0u;
  }
  if ((total_u16 & 1) && tid == 0) {
    s_chunk_counts[total_u16 - 1] = 0u;
  }
  __syncthreads();

  // Phase 1: zero-atomic contiguous chunk histogram (`kChunks` threads).
  const size_t chunk_len = (numel + static_cast<size_t>(kChunks) - 1u) /
                           static_cast<size_t>(kChunks);
  if (tid < kChunks) {
    const size_t start = static_cast<size_t>(tid) * chunk_len;
    const size_t end =
        (start + chunk_len < numel) ? (start + chunk_len) : numel;
    uint16_t* my_counts = s_chunk_counts + tid * count_stride;
    for (size_t i = start; i < end; ++i) {
      const int32_t expert_id =
          MapExpertId(topk_ids[i], expert_map, num_experts, map_size);
      if (expert_id >= 0) {
        my_counts[expert_id] = static_cast<uint16_t>(my_counts[expert_id] + 1u);
      }
    }
  }
  __syncthreads();

  // Phase 2A: parallel per-expert exclusive prefix sum across chunks.
  if (tid < num_experts) {
    uint16_t run = 0u;
    for (int32_t c = 0; c < kChunks; ++c) {
      const uint16_t v = s_chunk_counts[c * count_stride + tid];
      s_chunk_counts[c * count_stride + tid] = run;
      run = static_cast<uint16_t>(run + v);
    }
    s_expert_base[tid] = static_cast<int32_t>(run);
  }
  __syncthreads();

  // Phase 2B: padded expert offset prefix sum (<= 256 smem steps).
  if (tid == 0) {
    int32_t token_offset = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
      const int32_t count = s_expert_base[e];
      s_expert_base[e] = token_offset;
      const int32_t padded_count =
          (count + block_size - 1) / block_size * block_size;
      token_offset += padded_count;
    }
    s_expert_base[num_experts] = token_offset;
    *num_tokens_post_pad = token_offset;
  }
  __syncthreads();

  // Phase 2C: parallel `experts_ids` block fill (1 thread per expert).
  if (tid < num_experts) {
    const int32_t start_blk = s_expert_base[tid] / block_size;
    const int32_t end_blk = s_expert_base[tid + 1] / block_size;
    for (int32_t b = start_blk; b < end_blk; ++b) {
      experts_ids[b] = tid;
    }
  }

  // Phase 3: zero-atomic, order-preserving parallel scatter (`kChunks`
  // threads).
  if (tid < kChunks) {
    const size_t start = static_cast<size_t>(tid) * chunk_len;
    const size_t end =
        (start + chunk_len < numel) ? (start + chunk_len) : numel;
    uint16_t* my_offs = s_chunk_counts + tid * count_stride;
    for (size_t i = start; i < end; ++i) {
      const int32_t expert_id =
          MapExpertId(topk_ids[i], expert_map, num_experts, map_size);
      if (expert_id >= 0) {
        const uint16_t local_off = my_offs[expert_id];
        my_offs[expert_id] = static_cast<uint16_t>(local_off + 1u);
        sorted_token_ids[s_expert_base[expert_id] +
                         static_cast<int32_t>(local_off)] =
            static_cast<int32_t>(i);
      }
    }
  }
}

}  // namespace moe_align_block_size_detail

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_MOE_ALIGN_BLOCK_SIZE_KERNEL_CUH_
