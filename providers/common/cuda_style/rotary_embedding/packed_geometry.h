#pragma once

#include "geometry.h"

#include <infini/ops/runtime.h>
#include <optional>

namespace infini::ops::cuda_style {

inline RotaryGeometry packed_rotary_geometry(
    const Tensor &positions, const Tensor &query, const std::optional<Tensor> &key,
    const Tensor &cache, std::int64_t head_size, std::int64_t offset, bool is_neox,
    bool inverse) {
  const auto tokens = positions.numel();
  const auto rank = positions.ndim();
  const auto describe = [&](const Tensor &tensor) -> RotaryHeads {
    return {tokens ? tensor.numel() / tokens / head_size : 0, tensor.stride(rank - 1),
            tensor.ndim() == rank + 2 ? tensor.stride(-2) : head_size};
  };
  const auto query_heads = describe(query);
  return {tokens, cache.size(1), static_cast<Tensor::Size>(offset), cache.stride(0),
          query_heads, key ? describe(*key) : RotaryHeads{query_heads.count, 0, head_size},
          is_neox, inverse};
}

} // namespace infini::ops::cuda_style
