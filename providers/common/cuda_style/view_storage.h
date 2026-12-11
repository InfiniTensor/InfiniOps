#pragma once

#include <infini/ops/runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace infini::ops::cuda_style {

// Storage checks derived from the frozen CUDA binary view helper in InfiniOps
// 1ca4777610d77e9063fffdb975ab35da8466104d.
inline bool span_bytes(const Tensor &tensor, std::size_t &bytes) {
  if (tensor.shape().size() != tensor.strides().size() || !tensor.element_size())
    return false;
  for (auto dim : tensor.shape()) {
    if (!dim) {
      bytes = 0;
      return true;
    }
  }
  std::size_t last = 0;
  constexpr auto limit = std::numeric_limits<std::size_t>::max();
  for (std::size_t axis = 0; axis < tensor.ndim(); ++axis) {
    if (tensor.stride(axis) < 0)
      return false;
    const auto stride = static_cast<std::size_t>(tensor.stride(axis));
    const auto extent = tensor.size(axis) - 1;
    if (extent && stride > (limit - last) / extent)
      return false;
    last += extent * stride;
  }
  if (last == limit || last + 1 > limit / tensor.element_size())
    return false;
  bytes = (last + 1) * tensor.element_size();
  return tensor.data() != nullptr;
}

inline bool nonoverlapping_output(const Tensor &out) {
  if (out.shape().size() != out.strides().size() || out.HasBroadcastDim())
    return false;
  for (auto dim : out.shape())
    if (!dim)
      return true;
  std::vector<std::pair<std::size_t, std::size_t>> dimensions;
  for (std::size_t axis = 0; axis < out.ndim(); ++axis) {
    if (out.stride(axis) < 0)
      return false;
    if (out.size(axis) > 1)
      dimensions.emplace_back(out.stride(axis), out.size(axis));
  }
  std::sort(dimensions.begin(), dimensions.end());
  std::size_t span = 1;
  for (const auto &[stride, extent] : dimensions) {
    if (stride < span ||
        extent - 1 > (std::numeric_limits<std::size_t>::max() - span) / stride)
      return false;
    span += (extent - 1) * stride;
  }
  return true;
}

inline bool overlaps(const Tensor &a, std::size_t a_bytes, const Tensor &b, std::size_t b_bytes) {
  if (!a_bytes || !b_bytes)
    return false;
  const auto lhs = reinterpret_cast<std::uintptr_t>(a.data());
  const auto rhs = reinterpret_cast<std::uintptr_t>(b.data());
  return lhs <= rhs ? rhs - lhs < a_bytes : lhs - rhs < b_bytes;
}

} // namespace infini::ops::cuda_style
