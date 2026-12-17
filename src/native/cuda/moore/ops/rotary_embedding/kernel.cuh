#ifndef INFINI_OPS_MOORE_ROTARY_EMBEDDING_KERNEL_CUH_
#define INFINI_OPS_MOORE_ROTARY_EMBEDDING_KERNEL_CUH_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::moore_rotary_embedding_detail {

__global__ void RotateInterleaved(const int64_t* positions, const float* cache,
                                  int64_t cache_stride, int64_t query_stride,
                                  int64_t key_stride, int64_t query_head_stride,
                                  int64_t key_head_stride, size_t heads,
                                  size_t kv_heads, bool inverse,
                                  __mt_bfloat16* query, __mt_bfloat16* key);

struct alignas(16) Pack {
  __mt_bfloat16 values[8];
};

__global__ void RotatePacks(Pack* query, const Pack* cos_sin,
                            const int64_t* positions, ptrdiff_t token_stride,
                            ptrdiff_t head_stride, ptrdiff_t cache_stride,
                            size_t num_heads, bool inverse);

}  // namespace infini::ops::moore_rotary_embedding_detail

#endif
