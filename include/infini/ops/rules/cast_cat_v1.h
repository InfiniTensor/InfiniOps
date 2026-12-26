#pragma once
#include <infini/ops/rules/stateful_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support cast_cat(const Context &, const Args &args, const Attrs &attrs, bool require_storage, bool) {
  static_assert(Version == 1, "unsupported CastCat rule version");
  const auto &out = args.out;
  if (out.dtype() != DataType::kFloat32 || args.inputs.empty() || !out.ndim() ||
      out.ndim() > static_cast<std::size_t>(std::numeric_limits<int64_t>::max()))
    return Support::No("CastCat requires inputs and a non-scalar FP32 output");
  const auto rank = static_cast<int64_t>(out.ndim());
  if (attrs.dim < -rank || attrs.dim >= rank)
    return Support::No("CastCat axis outside output rank");
  const auto axis = static_cast<std::size_t>(attrs.dim < 0 ? attrs.dim + rank : attrs.dim);
  auto support = stateful_detail::view(out, true, require_storage);
  if (!support) return support;
  std::size_t remaining = out.size(axis);
  for (const auto &input : args.inputs) {
    if (input.dtype() != DataType::kBFloat16 || input.ndim() != out.ndim())
      return Support::No("CastCat requires BF16 inputs of the output rank");
    for (std::size_t d = 0; d < out.ndim(); ++d)
      if (d != axis && input.size(d) != out.size(d))
        return Support::No("CastCat extent mismatch outside axis");
    if (input.size(axis) > remaining) return Support::No("CastCat output too small");
    remaining -= input.size(axis);
    support = stateful_detail::view(input, false, require_storage);
    if (!support) return support;
    support = stateful_detail::relationship(input, out, require_storage);
    if (!support) return support;
  }
  return remaining ? Support::No("CastCat output too large") : Support::Yes();
}
} // namespace infini::ops::rules
