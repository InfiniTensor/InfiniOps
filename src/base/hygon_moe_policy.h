#pragma once
#include <cstddef>

namespace infini::ops::hygon_moe {
// The direct GEMV provider launches one grid row per route. Beyond this
// threshold, prefer the grouped provider when available.
constexpr std::size_t SparseRouteLimit(std::size_t experts) {
  return experts > 65535 / 4 ? 65535 : 4 * experts;
}
constexpr bool GroupedShape(std::size_t hidden, std::size_t intermediate,
                            std::size_t tile) {
  return (tile == 16 || tile == 32 || tile == 64) && hidden % 64 == 0 &&
         intermediate % 32 == 0;
}

// Query the linked provider, not the caller's compilation flags.
#define INFINIOPS_HYGON_MOE_GROUPED_CAPTURE 1
bool HasGroupedCapture();
}  // namespace infini::ops::hygon_moe
