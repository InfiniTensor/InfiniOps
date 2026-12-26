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

namespace infini::ops::cambricon {
struct RotaryHeads {
  std::size_t count;
  std::ptrdiff_t batch_stride, token_stride, head_stride;
};

struct RotaryGeometry {
  std::size_t tokens, sequence_length, width, offset;
  std::ptrdiff_t cache_stride;
  RotaryHeads query, key;
  bool is_neox, inverse;
};

void rotate_tokens(cnrtQueue_t, RotaryGeometry, const std::int64_t *positions,
                   void *query, void *key, const void *cache, bool fp32);
} // namespace infini::ops::cambricon
