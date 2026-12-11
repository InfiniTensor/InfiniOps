#pragma once

#include <infini/ops/rules/pooling_geometry_v1.h>
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support avg_pool2d(const Context &, const Args &args, const Attrs &attrs,
                   bool require_storage, bool) {
  static_assert(Version == 1, "unsupported AvgPool2d rule version");
  const auto &input = args.input, &out = args.out;
  const auto rank = input.ndim();
  const auto &stride = attrs.stride.empty() ? attrs.kernel : attrs.stride;
  if ((rank != 3 && rank != 4) || out.ndim() != rank || input.dtype() != out.dtype() ||
      attrs.kernel.size() != 2 || stride.size() != 2 || attrs.padding.size() != 2 ||
      attrs.divisor_override == 0)
    return Support::No("AvgPool2d has invalid rank, dtype or attributes");
  for (std::size_t axis = 0; axis < rank - 2; ++axis) {
    if (input.size(axis) != out.size(axis) || (axis == rank - 3 && !input.size(axis)))
      return Support::No("AvgPool2d must preserve batch and nonzero channels");
  }
  constexpr auto limit = std::numeric_limits<std::int32_t>::max();
  for (std::size_t axis = 0; axis < 2; ++axis) {
    const auto dim = input.size(rank - 2 + axis);
    const auto k = attrs.kernel[axis], s = stride[axis], p = attrs.padding[axis];
    if (!dim || dim > limit || k <= 0 || k > limit || s <= 0 || s > limit || p < 0 || p > k / 2)
      return Support::No("AvgPool2d has invalid spatial extents, window or padding");
    const auto extent = pooling_detail::output_extent(static_cast<std::int64_t>(dim),
                                                       k, s, p, attrs.ceil_mode);
    if (extent <= 0 || extent > limit ||
        out.size(rank - 2 + axis) != static_cast<Tensor::Size>(extent))
      return Support::No("AvgPool2d output shape differs from pooling geometry");
  }
  std::size_t elements = 0;
  if (!unary_detail::element_count(out, elements))
    return Support::No("AvgPool2d output element count exceeds the addressable range");
  return unary_detail::validate_storage(input, out, require_storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
