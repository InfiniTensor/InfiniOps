#pragma once

#include <infini/ops/rules/pooling_geometry_v1.h>
#include <infini/ops/rules/scalar_value_v1.h>
#include <infini/ops/rules/stateful_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support max_pool2d(const Context &, const Args &args, const Attrs &attrs, bool require_storage, bool) {
  static_assert(Version == 1, "unsupported MaxPool2d rule version");
  const auto &input = args.input, &out = args.out;
  const auto rank = input.ndim();
  const auto &stride = attrs.stride.empty() ? attrs.kernel : attrs.stride;
  if ((rank != 3 && rank != 4) || out.ndim() != rank ||
      !scalar_detail::floating_storage(input.dtype()) || out.dtype() != input.dtype() ||
      attrs.kernel.size() != 2 || stride.size() != 2 ||
      attrs.padding.size() != 2 || attrs.dilation.size() != 2)
    return Support::No("MaxPool2d has invalid rank, dtype or attributes");
  for (std::size_t axis = 0; axis < rank - 2; ++axis) {
    if (input.size(axis) != out.size(axis) || (axis == rank - 3 && !input.size(axis)))
      return Support::No("MaxPool2d must preserve batch and nonzero channels");
  }
  constexpr auto limit = std::numeric_limits<std::int32_t>::max();
  for (std::size_t axis = 0; axis < 2; ++axis) {
    const auto dim = input.size(rank - 2 + axis);
    const auto k = attrs.kernel[axis], s = stride[axis], p = attrs.padding[axis], d = attrs.dilation[axis];
    if (!dim || dim > limit || k <= 0 || k > limit || s <= 0 || s > limit ||
        p < 0 || p > k / 2 || d <= 0 || d > limit)
      return Support::No("MaxPool2d has invalid spatial extents, window, padding or dilation");
    const auto extent = pooling_detail::output_extent(static_cast<std::int64_t>(dim),
                                                       (k - 1) * d + 1, s, p, attrs.ceil_mode);
    if (extent <= 0 || extent > limit ||
        out.size(rank - 2 + axis) != static_cast<Tensor::Size>(extent))
      return Support::No("MaxPool2d output shape differs from pooling geometry");
  }
  const auto *indices = args.indices ? &*args.indices : nullptr;
  if (indices && (indices->dtype() != DataType::kInt64 || indices->shape() != out.shape()))
    return Support::No("MaxPool2d indices must be int64 with the value output shape");
  for (const auto *view : {&input, &out, indices}) {
    if (!view)
      continue;
    const auto valid = stateful_detail::view(*view, view != &input, require_storage);
    if (!valid)
      return valid;
  }
  auto valid = stateful_detail::relationship(input, out, require_storage);
  if (!valid || !indices)
    return valid;
  valid = stateful_detail::relationship(input, *indices, require_storage);
  return valid ? stateful_detail::relationship(out, *indices, require_storage) : valid;
}
} // namespace infini::ops::rules
