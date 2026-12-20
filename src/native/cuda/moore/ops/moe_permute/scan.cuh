#pragma once
#include <musa_runtime.h>

#include <cub/block/block_scan.cuh>
namespace infini::ops::moore_routing_detail {
template <bool Large, bool Inclusive = false>
__global__ void Scan(const int* ids, int* offsets, int* inv, int rows,
                     int experts) {
  __shared__ int counts[256];
  const int t = threadIdx.x;
  counts[t] = 0;
  __syncthreads();
  const int id = t < rows ? ids[t] : -1;
  const bool active = id >= 0 && id < experts;
  if (active) atomicAdd(counts + id, 1);
  if constexpr (Large) {
    for (int i = t + 256; i < rows; i += 256) {
      const int e = ids[i];
      if (unsigned(e) < unsigned(experts)) atomicAdd(counts + e, 1);
    }
  }
  __syncthreads();
  using Prefix = cub::BlockScan<int, 256>;
  __shared__ typename Prefix::TempStorage storage;
  int start;
  const int count = counts[t];
  Prefix(storage).ExclusiveSum(count, start);
  if (t < experts) offsets[t] = Inclusive ? start + count : start;
  if (!Inclusive && t == experts - 1) offsets[experts] = start + count;
  counts[t] = start;
  __syncthreads();
  if (t < rows) inv[t] = active ? atomicAdd(counts + id, 1) : -1;
  if constexpr (Large) {
    for (int i = t + 256; i < rows; i += 256) {
      const int e = ids[i];
      inv[i] = unsigned(e) < unsigned(experts) ? atomicAdd(counts + e, 1) : -1;
    }
  }
}
}  // namespace infini::ops::moore_routing_detail
