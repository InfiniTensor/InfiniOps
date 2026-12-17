#ifndef INFINI_OPS_MOORE_FLASH_ATTN_WITH_KVCACHE_APPEND_CACHE_H_
#define INFINI_OPS_MOORE_FLASH_ATTN_WITH_KVCACHE_APPEND_CACHE_H_

#include <musa_runtime_api.h>

#include "base/flash_attn_with_kvcache.h"

namespace infini::ops::native::moore {

bool TryAppendDecodeCache(Tensor k_cache, Tensor v_cache, Tensor k, Tensor v,
                          Tensor past, Tensor rows, int32_t* lengths,
                          musaStream_t stream);

}  // namespace infini::ops::native::moore

#endif  // INFINI_OPS_MOORE_FLASH_ATTN_WITH_KVCACHE_APPEND_CACHE_H_
