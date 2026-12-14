#pragma once

#include "native/cuda/ops/moe_align_block_size/kernel.cuh"

namespace infini::ops::hygon_moe {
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
