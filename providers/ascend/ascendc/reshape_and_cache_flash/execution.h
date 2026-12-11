#pragma once

#include <infini/ops/rules/stateful_views_v1.h>

namespace infini::ops::ascend::cache {
struct Geometry {
  std::size_t tokens, heads, width, page, blocks, element_size;
  Tensor::Stride key_token, key_head, value_token, value_head;
  Tensor::Stride key_cache_block, key_cache_page, key_cache_head;
  Tensor::Stride value_cache_block, value_cache_page, value_cache_head;
};

inline Geometry prepare(const Tensor &key, const Tensor &value, const Tensor &slots,
                        const Tensor &kc, const Tensor &vc) {
  return {slots.size(0), key.size(1), key.size(2), kc.size(1), kc.size(0), key.element_size(),
          key.stride(0), key.stride(1), value.stride(0), value.stride(1),
          kc.stride(0), kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1), vc.stride(2)};
}

inline bool indexable(const Tensor &tensor, bool writable) {
  constexpr auto signed_limit = std::size_t(std::numeric_limits<std::int64_t>::max());
  if (!rules::stateful_detail::view(tensor, writable, false))
    return false;
  for (auto extent : tensor.shape()) {
    if (extent > signed_limit)
      return false;
  }
  if (!tensor.numel())
    return true;
  std::size_t bytes;
  return rules::unary_detail::byte_span(tensor, bytes) && bytes <= signed_limit;
}

// The admitted ranks and the positive page size are checked by the caller's
// public contract or its frozen legacy support query.
inline bool supports_geometry(const Tensor &key, const Tensor &value, const Tensor &slots,
                              const Tensor &kc, const Tensor &vc) {
  constexpr auto signed_limit = std::size_t(std::numeric_limits<std::int64_t>::max());
  // The fixed AscendC kernel allocates a single on-chip head buffer.
  if (key.size(2) > 1024 || kc.size(0) > signed_limit / kc.size(1))
    return false;
  return indexable(key, false) && indexable(value, false) && indexable(slots, false) &&
         indexable(kc, true) && indexable(vc, true);
}

INFINIOPS_INTERNAL void submit(const Geometry &geometry, void *stream, const void *key,
                              const void *value, const void *slots, void *key_cache,
                              void *value_cache);
} // namespace infini::ops::ascend::cache
