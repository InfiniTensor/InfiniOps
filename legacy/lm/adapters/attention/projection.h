#pragma once
#include <tuple>

namespace infini::ops::compat {
inline auto projection_values(const FlashAttnWithKvcacheConfig &config) {
  return std::make_tuple(config.logical_kv_upper_bound());
}
} // namespace infini::ops::compat
