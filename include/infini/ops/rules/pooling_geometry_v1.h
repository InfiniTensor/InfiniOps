#pragma once

#include <cstdint>

namespace infini::ops::rules::pooling_detail {
// The caller bounds the spatial, kernel, stride, padding and dilation inputs.
inline std::int64_t output_extent(std::int64_t input, std::int64_t effective_kernel,
                                  std::int64_t stride, std::int64_t padding, bool ceil_mode) {
  const auto numerator = input + 2 * padding - effective_kernel + (ceil_mode ? stride - 1 : 0);
  if (numerator < 0)
    return 0;
  const auto extent = numerator / stride + 1;
  return ceil_mode && (extent - 1) * stride >= input + padding ? extent - 1 : extent;
}
} // namespace infini::ops::rules::pooling_detail
