#pragma once
#include <tuple>

namespace infini::ops::compat {
inline auto projection_values(const TopkSoftmaxConfig &config) {
  return std::make_tuple(config.softcap(), config.min_sum());
}
} // namespace infini::ops::compat
