#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/ops/paged_index_scores/address.cuh"
namespace infini::ops::sparse_gather_map {
// Local rows remain in place. Each selected global latent is unpacked to
// the appended tile, while padding is excluded from the softmax denominator.
static __global__ void Map(const int* window, const int* selected,
                           const int* pages, const int* requests,
                           const int* lengths, int size, int pool, int base,
                           int* physical, int* joint, int64_t n, int width,
                           int k, int groups, int cols) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(gridDim.x) * blockDim.x) {
    int r = i / (width + k), j = i % (width + k);
    if (j < width) {
      int id = window[int64_t(r) * width + j];
      joint[i] = id >= 0 && id < base ? id : -1;
    } else {
      int s = r * k + j - width;
      int p = paged_index::Physical(pages, groups, cols, size, pool,
                                    requests[r], lengths[r], selected[s]);
      physical[s] = p;
      joint[i] = p < 0 ? -1 : base + s;
    }
  }
}
}  // namespace infini::ops::sparse_gather_map
