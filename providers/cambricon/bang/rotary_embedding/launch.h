#pragma once

#include <cnrt.h>
#include <cstddef>
#include <cstdint>

namespace infini::ops {

template <class T, class TCache>
void LaunchRotaryEmbeddingCambricon(
    cnrtQueue_t queue, int core_per_cluster, int cluster_count,
    const std::int64_t *positions, T *data, const TCache *cache,
    std::size_t tokens, std::size_t sequence_length, std::size_t heads,
    std::size_t rotary_width, std::size_t offset, std::ptrdiff_t batch_stride,
    std::ptrdiff_t token_stride, std::ptrdiff_t head_stride,
    std::ptrdiff_t cache_stride, bool is_neox, bool inverse);

} // namespace infini::ops
