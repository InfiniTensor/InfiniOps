#pragma once
#include <tuple>

namespace infini::ops::compat {
inline auto projection_values(const GemmConfig &config) {
  return std::make_tuple(config.fp32_precision() == GemmConfig::Fp32Precision::FullFp32);
}
} // namespace infini::ops::compat
