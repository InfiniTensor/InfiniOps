#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

#include <cmath>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support embedding(const Context &, const Args &args, const Attrs &attrs,
                  bool require_storage, bool) {
  static_assert(Version == 1, "unsupported Embedding rule version");
  const auto &input = args.input;
  const auto &weight = args.weight;
  const auto &out = args.out;
  if (input.dtype() != DataType::kInt32 && input.dtype() != DataType::kInt64 &&
      input.dtype() != DataType::kUInt32 && input.dtype() != DataType::kUInt64)
    return Support::No("Embedding indices require a 32- or 64-bit integer dtype");
  if ((weight.dtype() != DataType::kFloat32 && weight.dtype() != DataType::kFloat16 &&
       weight.dtype() != DataType::kBFloat16) || out.dtype() != weight.dtype())
    return Support::No("Embedding requires a matching floating-point table and output dtype");
  if (weight.ndim() != 2 || out.ndim() != input.ndim() + 1 ||
      out.size(-1) != weight.size(1))
    return Support::No("Embedding output must append the table width to the index shape");
  const auto index_shape = input.shape();
  const auto output_shape = out.shape();
  if (!std::equal(index_shape.begin(), index_shape.end(), output_shape.begin()))
    return Support::No("Embedding index and output prefixes differ");
  std::size_t indices = 0, elements = 0;
  if (!unary_detail::element_count(input, indices) ||
      !unary_detail::element_count(weight, elements) ||
      !unary_detail::element_count(out, elements) ||
      weight.size(0) > static_cast<std::size_t>(std::numeric_limits<int64_t>::max()))
    return Support::No("Embedding element count exceeds indexing range");
  if (indices && (!weight.size(0) || !weight.size(1)))
    return Support::No("Embedding requires a nonempty table for nonempty indices");
  const auto rows = static_cast<int64_t>(weight.size(0));
  if (attrs.padding_idx && (*attrs.padding_idx < -rows || *attrs.padding_idx >= rows))
    return Support::No("Embedding padding index is outside the table");
  if (attrs.max_norm && (!std::isfinite(*attrs.max_norm) || *attrs.max_norm < 0 ||
                         std::isnan(attrs.norm_type)))
    return Support::No("Embedding renormalization requires a finite nonnegative maximum and a defined norm");

  auto valid = unary_detail::validate_storage(input, out, require_storage,
                                              unary_detail::Aliasing::Disjoint);
  if (!valid)
    return valid;
  valid = unary_detail::validate_storage(weight, out, require_storage,
                                         unary_detail::Aliasing::Disjoint);
  if (!valid || !attrs.max_norm || !indices)
    return valid;
  return unary_detail::validate_storage(input, weight, require_storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
