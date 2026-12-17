#ifndef INFINI_OPS_NVIDIA_MOE_ALIGN_BLOCK_SIZE_KERNEL_CUH_
#define INFINI_OPS_NVIDIA_MOE_ALIGN_BLOCK_SIZE_KERNEL_CUH_

#include <cstddef>
#include <cstdint>

namespace infini::ops {
namespace nvidia_moe_align_block_size_detail {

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

// Use one cursor per warp and expert for long inputs. Limit the shared
// storage to 9 * 1024 counters plus the 256 scan entries.
inline int PlacementWarps(size_t pairs, int64_t experts) {
  return pairs >= 512 && experts <= 1024 ? 8 : 1;
}

__global__ void MoeAlignBlockSizeKernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ experts_ids,
    int32_t* __restrict__ num_tokens_post_pad, size_t numel,
    int32_t num_experts, int32_t block_size, size_t sorted_token_ids_size,
    size_t experts_ids_size, int32_t map_size, int warps) {
  extern __shared__ int32_t shared[];
  int32_t* offsets = shared;  // count, then block start
  int32_t* cursors = shared + num_experts;
  int32_t* chunk_total = cursors + warps * num_experts;
  const int warp = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  // Split the original order into contiguous, warp-aligned intervals.
  const size_t span = ((numel + 32 * warps - 1) / (32 * warps)) * 32;
  const size_t first = warp * span;
  const size_t last = first + span < numel ? first + span : numel;
  const int32_t threads = static_cast<int32_t>(blockDim.x);

  for (size_t i = threadIdx.x; i < sorted_token_ids_size; i += blockDim.x) {
    sorted_token_ids[i] = static_cast<int32_t>(numel);
  }
  for (size_t i = threadIdx.x; i < experts_ids_size; i += blockDim.x) {
    experts_ids[i] = -1;
  }
  for (int e = threadIdx.x; e < warps * num_experts; e += threads)
    cursors[e] = 0;
  __syncthreads();
  if (warp < warps) {
    for (size_t i = first + lane; i < last; i += 32) {
      const int expert =
          MapExpertId(topk_ids[i], expert_map, num_experts, map_size);
      if (expert >= 0) atomicAdd(&cursors[warp * num_experts + expert], 1);
    }
  }
  __syncthreads();

  // Exclusive per-expert prefix sums give disjoint ranges in warp order.
  for (int e = threadIdx.x; e < num_experts; e += threads) {
    int count = 0;
    for (int w = 0; w < warps; ++w) {
      int& c = cursors[w * num_experts + e];
      const int local = c;
      c = count;
      count += local;
    }
    offsets[e] = (count + block_size - 1) / block_size * block_size;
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

    for (int32_t i = running; i < running + padded; i += block_size) {
      experts_ids[i / block_size] = e;
    }
    running += padded;
  }
  __syncthreads();

  // Within a warp, reserve one range per expert in each tile and use
  // the lower matching lanes to determine stable token positions.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  if (warp >= warps) return;
  cursors += warp * num_experts;
  for (size_t start = first; start < last; start += 32) {
    const size_t i = start + lane;
    const int expert =
        i < numel ? MapExpertId(topk_ids[i], expert_map, num_experts, map_size)
                  : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, expert);
    if (expert >= 0) {
      const int leader = __ffs(peers) - 1;
      int pos = 0;
      if (lane == leader) {
        pos = offsets[expert] + cursors[expert];
        cursors[expert] += __popc(peers);
      }
      pos = __shfl_sync(peers, pos, leader);
      sorted_token_ids[pos + __popc(peers & ((1u << lane) - 1))] =
          static_cast<int32_t>(i);
    }
    __syncwarp();
  }
#else
  if (threadIdx.x == 0)
    for (size_t i = 0; i < numel; ++i) {
      const int expert =
          MapExpertId(topk_ids[i], expert_map, num_experts, map_size);
      if (expert >= 0)
        sorted_token_ids[offsets[expert]++] = static_cast<int32_t>(i);
    }
#endif
}

}  // namespace nvidia_moe_align_block_size_detail
}  // namespace infini::ops

#endif  // INFINI_OPS_NVIDIA_MOE_ALIGN_BLOCK_SIZE_KERNEL_CUH_
