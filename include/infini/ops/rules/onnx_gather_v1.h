#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support onnx_gather(const Context &, const Args &a, const Attrs &attr,
                    bool require_storage, bool) {
  static_assert(Version == 1, "unsupported Gather version");
  const auto &x = a.input;
  const auto &i = a.indices;
  const auto &y = a.out;
  const auto rank = static_cast<int64_t>(x.ndim());
  if (attr.axis < -rank || attr.axis >= rank || x.dtype() != y.dtype() ||
      (i.dtype() != DataType::kInt32 && i.dtype() != DataType::kInt64))
    return Support::No("invalid Gather axis or dtype");
  const auto axis = static_cast<std::size_t>(attr.axis < 0 ? attr.axis + rank : attr.axis);
  if (y.ndim() != x.ndim() - 1 + i.ndim())
    return Support::No("Gather output rank mismatch");
  for (std::size_t d = 0; d < y.ndim(); ++d) {
    const auto expected = d < axis ? x.size(d) : d < axis + i.ndim()
        ? i.size(d - axis) : x.size(d - i.ndim() + 1);
    if (y.size(d) != expected)
      return Support::No("Gather output shape mismatch");
  }
  std::size_t nx, ni, ny;
  if (!unary_detail::element_count(x, nx) || !unary_detail::element_count(i, ni) ||
      !unary_detail::element_count(y, ny) || (ny != 0 && nx == 0))
    return Support::No("Gather has an empty or overflowing indexed domain");
  auto valid = unary_detail::validate_storage(x, y, require_storage,
                                              unary_detail::Aliasing::Disjoint);
  if (!valid) return valid;
  return unary_detail::validate_storage(i, y, require_storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
