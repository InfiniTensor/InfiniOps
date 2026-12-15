#include "kernel.cuh"

namespace infini::ops::moore_mla_cache_restore_batch_infinilm_detail {

__global__ void Restore(Batch batch, int64_t window, int64_t page_size) {
  const auto cache = batch.caches[blockIdx.y];
  if (blockIdx.x >= cache.length || blockIdx.x < *cache.accepted) return;
  const auto slot = (cache.start + blockIdx.x) % window;
  const auto page = slot / page_size, row = slot % page_size;
  const auto values = page * cache.stride + row * 576;
  for (size_t i = threadIdx.x; i < 576; i += blockDim.x)
    cache.live[values + i] = cache.saved[values + i];
  const auto scales = page * cache.stride + page_size * 576 + row * 8;
  if (threadIdx.x < 8)
    cache.live[scales + threadIdx.x] = cache.saved[scales + threadIdx.x];
}

}  // namespace infini::ops::moore_mla_cache_restore_batch_infinilm_detail
