#pragma once
#include <cstddef>

namespace infini::ops::hygon_moe {
// The direct GEMV provider launches one grid row per route. Beyond this
// threshold the grouped provider wins, but cannot yet be graph captured.
constexpr std::size_t SparseRouteLimit(std::size_t experts) {
  return experts > 65535 / 4 ? 65535 : 4 * experts;
}
}  // namespace infini::ops::hygon_moe
