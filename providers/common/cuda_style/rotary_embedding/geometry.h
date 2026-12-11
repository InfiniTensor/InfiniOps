#pragma once

#include <cstddef>
#include <cstdint>

namespace infini::ops::cuda_style {

struct RotaryHeads {
  std::size_t count;
  std::int64_t token_stride;
  std::int64_t head_stride;
};

struct RotaryGeometry {
  std::size_t token_count, width, offset;
  std::int64_t cache_row_stride;
  RotaryHeads query, key;
  bool is_neox, inverse;
};

} // namespace infini::ops::cuda_style
