#include "kernel.cuh"

namespace infini::ops::moore_reshape_and_cache_flash_detail {

__global__ void CopyToken(uint4* key_cache, uint4* value_cache,
                          const uint4* key, const uint4* value,
                          const int64_t* slots, ptrdiff_t key_stride,
                          ptrdiff_t value_stride) {
  const int token = blockIdx.y;
  const int pack = blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t slot = slots[token];
  if (slot < 0) return;
  const uint4 k = key[token * key_stride + pack];
  const uint4 v = value[token * value_stride + pack];
  key_cache[slot * kPacks + pack] = k;
  value_cache[slot * kPacks + pack] = v;
}

}  // namespace infini::ops::moore_reshape_and_cache_flash_detail
