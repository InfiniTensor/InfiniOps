#pragma once

#include <cnrt.h>

#include <cstddef>

namespace infini::ops {
template <class T>
void ReshapeAndCacheFlashUnion(
    int core_per_cluster, int cluster_count, cnrtQueue_t queue, const void *key,
    const void *value, const void *slots, void *key_cache, void *value_cache,
    std::size_t num_tokens, std::size_t num_heads, std::size_t head_size,
    std::size_t block_size, std::ptrdiff_t key_token_stride,
    std::ptrdiff_t value_token_stride, std::ptrdiff_t key_head_stride,
    std::ptrdiff_t value_head_stride, std::ptrdiff_t key_cache_block_stride,
    std::ptrdiff_t value_cache_block_stride, std::ptrdiff_t key_cache_page_stride,
    std::ptrdiff_t value_cache_page_stride, std::ptrdiff_t key_cache_head_stride,
    std::ptrdiff_t value_cache_head_stride);
} // namespace infini::ops
