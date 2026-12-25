#pragma once
#include "portable.h"

namespace infini::ops::portable {
// Packed and padded sequences share the same lower-right aligned mask.
// Empty attention rows are zero, including a sequence with no keys.
inline void attend(Buffer &q, Buffer &k, Buffer &v, Buffer &out, Index start_q, Index start_k,
                   Index rows, Index keys, Index heads, Index kv_heads, Index width, Real scale,
                   bool causal, const std::vector<Index> &window, const Buffer *pages = nullptr,
                   Index page_size = 0, Index table_base = 0) {
  if (rows < 0 || keys < 0 || !kv_heads || !width || heads % kv_heads)
    throw std::invalid_argument("invalid grouped attention geometry");
  std::vector<Real> scores(keys);
  for (Index i = 0; i < rows; ++i) {
    const auto center = i + keys - rows;
    const auto left = window[0] < 0 ? 0 : std::max<Index>(0, center - window[0]);
    const auto right =
        causal ? center : (window[1] < 0 ? keys - 1 : std::min(keys - 1, center + window[1]));
    for (Index h = 0; h < heads; ++h) {
      const auto base = ((start_q + i) * heads + h) * width;
      auto offset = [&](Index j) {
        Index row = start_k + j;
        if (pages) {
          const Index page = (*pages)[table_base + j / page_size];
          if (page < 0 || std::size_t(page) >= k.size() / width / kv_heads / page_size)
            throw std::out_of_range("attention page");
          row = page * page_size + j % page_size;
        }
        return (row * kv_heads + h / (heads / kv_heads)) * width;
      };
      Real peak = -std::numeric_limits<Real>::infinity(), total = 0;
      for (Index j = left; j <= right; ++j) {
        Real dot = 0;
        for (Index d = 0; d < width; ++d)
          dot += q[base + d] * k[offset(j) + d];
        scores[j] = dot * scale;
        peak = std::max(peak, scores[j]);
      }
      for (Index j = left; j <= right; ++j)
        total += (scores[j] = std::exp(scores[j] - peak));
      for (Index d = 0; d < width; ++d) {
        Real sum = 0;
        for (Index j = left; j <= right; ++j)
          sum += scores[j] * v[offset(j) + d];
        out.set(base + d, left > right ? 0 : sum / total);
      }
    }
  }
}
} // namespace infini::ops::portable
