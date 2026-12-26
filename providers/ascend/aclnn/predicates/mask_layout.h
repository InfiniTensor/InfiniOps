#pragma once

#include <cstdint>
#include <limits>

namespace infini::ops::ascend::predicates {

// A last-axis all reduction reads two halves of a packed parent. For odd
// widths the halves share the middle element. Also allow one column
// expanded back to exactly the packed width. Strides are in elements.
template<class Shape, class Strides>
bool packed_mask_view(const Shape &shape, const Strides &strides) {
  const auto rank = shape.size();
  if (rank < 2 || rank > 8 || rank != strides.size() || (strides[rank - 1] != 1 && strides[rank - 1] != 0))
    return false;
  constexpr auto limit = std::uint64_t(std::numeric_limits<std::int64_t>::max());
  const auto width = static_cast<std::uint64_t>(shape[rank - 1]);
  if (!width || width > limit) return false;
  const bool column = strides[rank - 1] == 0;
  std::uint64_t step = 0;
  for (auto i = rank - 1; i > 0; --i) {
    const auto n = static_cast<std::uint64_t>(shape[i - 1]);
    if (!n || n > limit) return false;
    if (n == 1) continue;
    const auto stride = static_cast<std::uint64_t>(strides[i - 1]);
    if (!step) {
      if (stride > limit || (column ? stride : (stride + 1) / 2) != width) return false;
      step = stride;
    }
    if (stride != step || step > limit / n) return false;
    step *= n;
  }
  return step != 0;
}

} // namespace infini::ops::ascend::predicates
