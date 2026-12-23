// Adapted from InfiniOps 4d32ac4, src/native/cuda/ops/ple_embedding_lookup/kernel.cuh.
#pragma once

namespace infini::ops::nvidia::ple_embedding_lookup {

// Passed by value so graph nodes capture the addresses without a device pointer
// table.
struct PleShardViews {
  const void* data[128];
};
template <typename T, int kBlockSize>
__global__ void PleEmbeddingLookupKernel(
    T* __restrict__ out, const int64_t* __restrict__ ids, PleShardViews shards,
    int64_t rows_per_shard, int64_t first_shard, int64_t num_shards,
    int64_t pairs, int64_t head_dim) {
  const int64_t pair =
      static_cast<int64_t>(blockIdx.x) * kBlockSize + threadIdx.x;
  if (pair >= pairs) return;
  const int64_t row = ids[pair];
  const int64_t shard = row < 0 ? 0 : row / rows_per_shard;
  T* destination = out + pair * head_dim;
  const int64_t local_shard = shard - first_shard;
  if (row < 0 || local_shard < 0 || local_shard >= num_shards) {
    // Another rank owns this row; its partial vector is zero here.
    for (int64_t d = 0; d < head_dim; ++d) destination[d] = static_cast<T>(0);
    return;
  }
  const int64_t local_row = row - shard * rows_per_shard;
  const T* source =
      static_cast<const T*>(shards.data[local_shard]) + local_row * head_dim;
  for (int64_t d = 0; d < head_dim; ++d) destination[d] = source[d];
}

} // namespace infini::ops::nvidia::ple_embedding_lookup
