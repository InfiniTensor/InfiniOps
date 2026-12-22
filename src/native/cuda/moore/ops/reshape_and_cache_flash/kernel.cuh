#ifndef INFINI_OPS_MOORE_RESHAPE_AND_CACHE_FLASH_KERNEL_CUH_
#define INFINI_OPS_MOORE_RESHAPE_AND_CACHE_FLASH_KERNEL_CUH_

#include <musa_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::moore_reshape_and_cache_flash_detail {

constexpr int kPacks = 128;
constexpr int kThreads = 32;
void PrivateWrite(void*, unsigned char*, const void*, const void*,
                  const int64_t*, int, int, int, musaStream_t);

__global__ void CopyToken(uint4* key_cache, uint4* value_cache,
                          const uint4* key, const uint4* value,
                          const int64_t* slots, ptrdiff_t key_stride,
                          ptrdiff_t value_stride);

}  // namespace infini::ops::moore_reshape_and_cache_flash_detail

#endif
