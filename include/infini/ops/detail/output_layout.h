#pragma once

#include <infini/ops/runtime.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace infini::ops::detail {

enum class OutputLayout { Disjoint, Overlapping, Unproven };

// Fast proofs have no element-count limit. Only the exact higher-rank fallback
// is bounded, so validating an adversarial layout cannot allocate without bound.
inline OutputLayout classify_output_layout(const Tensor &tensor,
                                           std::size_t enumeration_budget = 65536) {
  if (tensor.shape().size() != tensor.strides().size())
    return OutputLayout::Unproven;
  for (auto extent : tensor.shape())
    if (!extent)
      return OutputLayout::Disjoint;
  std::vector<std::pair<std::size_t, std::size_t>> axes;
  for (std::size_t i = 0; i < tensor.ndim(); ++i) {
    if (tensor.stride(i) < 0)
      return OutputLayout::Unproven;
    if (tensor.size(i) <= 1)
      continue;
    if (!tensor.stride(i))
      return OutputLayout::Overlapping;
    axes.emplace_back(static_cast<std::size_t>(tensor.stride(i)), tensor.size(i));
  }
  std::sort(axes.begin(), axes.end());
  bool separated = true;
  std::size_t span = 1;
  for (const auto &[stride, extent] : axes) {
    separated = separated && stride >= span;
    if (extent - 1 > (std::numeric_limits<std::size_t>::max() - span) / stride)
      return OutputLayout::Unproven;
    span += (extent - 1) * stride;
  }
  if (separated)
    return OutputLayout::Disjoint;
  if (axes.size() == 2) {
    const auto divisor = std::gcd(axes[0].first, axes[1].first);
    // A collision needs the smallest nonzero integer cancellation of strides
    // to fit inside BOTH coordinate-difference ranges.
    const bool collision = axes[1].first / divisor < axes[0].second &&
                           axes[0].first / divisor < axes[1].second;
    return collision ? OutputLayout::Overlapping : OutputLayout::Disjoint;
  }
  std::size_t count = 1;
  for (const auto &[stride, extent] : axes) {
    (void)stride;
    if (extent > enumeration_budget / count)
      return OutputLayout::Unproven;
    count *= extent;
  }
  std::unordered_set<std::size_t> offsets;
  offsets.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    std::size_t remaining = index, offset = 0;
    for (const auto &[stride, extent] : axes) {
      offset += (remaining % extent) * stride;
      remaining /= extent;
    }
    if (!offsets.insert(offset).second)
      return OutputLayout::Overlapping;
  }
  return OutputLayout::Disjoint;
}

} // namespace infini::ops::detail
