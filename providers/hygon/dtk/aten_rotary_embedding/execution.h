#pragma once
#include "submission.h"

namespace infini::ops::hygon::linked_torch {
// Callers retain their frozen empty-input/stream policy. Views are bound only
// when used, so a missing key never creates a key view. The two preparation
// orders and the typed query temporary's lifetime intentionally differ.
template <bool QueryBeforeCache, class BindPositions, class BindQuery,
          class BindCache, class BindKey>
inline void execute_packed_rotary_nonempty(
    const cuda_style::RotaryGeometry &geometry, std::int64_t head_size,
    bool has_key, BindPositions bind_positions, BindQuery bind_query,
    BindCache bind_cache, BindKey bind_key) {
  const auto positions = bind_positions();
  if constexpr (QueryBeforeCache) {
    const auto query = bind_query();
    const auto cache = bind_cache();
    apply_packed_rotary(query, positions, cache, geometry, geometry.query, head_size);
    if (has_key) {
      const auto key = bind_key();
      apply_packed_rotary(key, positions, cache, geometry, geometry.key, head_size);
    }
  } else {
    const auto cache = bind_cache();
    apply_packed_rotary(bind_query(), positions, cache, geometry, geometry.query, head_size);
    if (has_key)
      apply_packed_rotary(bind_key(), positions, cache, geometry, geometry.key, head_size);
  }
}
} // namespace infini::ops::hygon::linked_torch
