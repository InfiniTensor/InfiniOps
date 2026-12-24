#pragma once

#include <infini/ops/rules/reduction_axis_v1.h>

namespace infini::ops::cuda_style {

inline constexpr std::size_t softmax_grid_extent = 65535;

inline Support softmax_domain(const Tensor &input, const Tensor &out, std::int64_t dim) {
  if (input.dtype() != out.dtype())
    return Support::No("Softmax requires matching storage types");
  std::size_t axis = 0;
  if (!rules::reduction_detail::axis_index(input, dim, axis))
    return Support::No("pinned NVIDIA Softmax axis is out of range");
  const auto width = input.size(axis);
  if (width && out.numel() / width > softmax_grid_extent * softmax_grid_extent)
    return Support::No("pinned NVIDIA Softmax exceeds the row grid limit");
  return Support::Yes();
}

} // namespace infini::ops::cuda_style
