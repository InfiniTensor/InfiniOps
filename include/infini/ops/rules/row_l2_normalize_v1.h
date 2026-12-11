#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

#include <cmath>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support row_l2_normalize(const Context &, const Args &args, const Attrs &attrs,
                         bool require_storage, bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported row L2 normalization rule version");
  const auto &input = args.input;
  const auto &out = args.out;
  if (input.ndim() != 2 || input.shape() != out.shape() || input.dtype() != out.dtype())
    return Support::No("row L2 normalization requires matching rank-two tensors");
  if (!std::isfinite(attrs.eps) || attrs.eps < 0)
    return Support::No("row L2 normalization epsilon must be finite and nonnegative");
  return unary_detail::validate_storage(input, out, require_storage,
      permits_exact_input_alias ? unary_detail::Aliasing::ExactInput
                                : unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
