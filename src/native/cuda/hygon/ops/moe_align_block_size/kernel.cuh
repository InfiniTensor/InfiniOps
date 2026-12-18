#pragma once

#include "native/cuda/ops/moe_align_block_size/kernel.cuh"

namespace infini::ops::hygon_moe {
// Each bit represents one input route. Popcounts give a stable position
// even when the expert map aliases several global experts to one local ID.
template <int MaxPairs>
__global__ void AlignSparse(const int* ids, const int* map, int* sorted,
                            int* blocks, int* count, int pairs, int experts,
                            int tile, size_t capacity, size_t block_capacity,
                            int map_size) {
  constexpr int groups = MaxPairs / 32;
  __shared__ unsigned masks[groups][128];
  __shared__ int starts[129];
  __shared__ int sums[4];
  const int tid = threadIdx.x, lane = tid % 32, group = tid / 32;
  for (size_t i = tid; i < capacity; i += blockDim.x) sorted[i] = pairs;
  for (size_t i = tid; i < block_capacity; i += blockDim.x) blocks[i] = -1;
  for (int i = tid; i < groups * 128; i += blockDim.x)
    masks[i / 128][i % 128] = 0;
  __syncthreads();
  for (int i = tid; i < pairs; i += blockDim.x) {
    int e = moe_align_block_size_detail::MapExpertId(ids[i], map, experts,
                                                     map_size);
    if (e >= 0) atomicOr(&masks[i / 32][e], 1u << lane);
  }
  __syncthreads();

  // Exclusive scan of padded sizes for up to four groups of 32 experts.
  int total = 0;
  if (tid < 128) {
#pragma unroll
    for (int i = 0; i < groups; ++i) total += __popc(masks[i][tid]);
    if (total) total = (1 + (total - 1) / tile) * tile;
    for (int d = 1; d < 32; d *= 2) {
      int prev = __shfl_up(total, d, 32);
      if (lane >= d) total += prev;
    }
    if (lane == 31) sums[group] = total;
  }
  __syncthreads();
  if (tid < 128) {
    for (int i = 0; i < group; ++i) total += sums[i];
    starts[tid + 1] = total;
    if (tid == 0) starts[0] = 0;
    if (tid == 127) *count = total;
  }
  __syncthreads();
  if (tid < experts)
    for (int i = starts[tid]; i < starts[tid + 1]; i += tile)
      blocks[i / tile] = tid;
  for (int i = tid; i < pairs; i += blockDim.x) {
    int e = moe_align_block_size_detail::MapExpertId(ids[i], map, experts,
                                                     map_size);
    if (e < 0) continue;
    int pos = starts[e] + __popc(masks[i / 32][e] & ((1u << lane) - 1));
    for (int j = 0; j < i / 32; ++j) pos += __popc(masks[j][e]);
    sorted[pos] = i;
  }
}

// Disjoint consecutive slices rather than atomic scatter: routes for a given
// expert must remain in ascending order, including after expert remapping.
template <int Parts>
__global__ void AlignRoutes(const int* ids, const int* map, int* sorted,
                            int* blocks, int* count, int pairs, int experts,
                            int tile, size_t capacity, size_t block_capacity,
                            int map_size) {
  using moe_align_block_size_detail::MapExpertId;
  extern __shared__ int offsets[];
  int* starts = offsets + Parts * experts;
  const int tid = threadIdx.x;
  for (size_t i = tid; i < capacity; i += blockDim.x) sorted[i] = pairs;
  for (size_t i = tid; i < block_capacity; i += blockDim.x) blocks[i] = -1;
  for (int i = tid; i < Parts * experts; i += blockDim.x) offsets[i] = 0;
  __syncthreads();

  const int first = size_t(pairs) * tid / Parts;
  const int last = size_t(pairs) * (tid + 1) / Parts;
  if (tid < Parts) {
    for (int i = first; i < last; ++i) {
      const int e = MapExpertId(ids[i], map, experts, map_size);
      if (e >= 0) ++offsets[e * Parts + tid];
    }
  }
  __syncthreads();
  if (tid < experts) {
    int sum = 0;
    for (int i = 0; i < Parts; ++i) {
      const int idx = tid * Parts + i;
      const int n = offsets[idx];
      offsets[idx] = sum;
      sum += n;
    }
    starts[tid] = ((sum + tile - 1) / tile) * tile;
  }
  __syncthreads();
  if (tid == 0) {
    int base = 0;
    for (int e = 0; e < experts; ++e) {
      const int size = starts[e];
      starts[e] = base;
      base += size;
    }
    starts[experts] = base;
    *count = base;
  }
  __syncthreads();
  if (tid < experts) {
    for (int i = starts[tid]; i < starts[tid + 1]; i += tile)
      blocks[i / tile] = tid;
  }
  if (tid < Parts) {
    for (int i = first; i < last; ++i) {
      const int e = MapExpertId(ids[i], map, experts, map_size);
      if (e >= 0) sorted[starts[e] + offsets[e * Parts + tid]++] = i;
    }
  }
}
}  // namespace infini::ops::hygon_moe
