#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

#include <cmath>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support fused_add_rms_norm(const Context &, const Args &args, const Attrs &attrs,
                          bool require_storage, bool) {
  static_assert(Version == 1, "unsupported fused residual RMS rule version");
  const auto &input = args.input;
  const auto &residual = args.residual;
  if (!input.ndim() || !input.size(-1) || input.shape() != residual.shape() ||
      input.dtype() != residual.dtype() ||
      !std::isfinite(attrs.epsilon) || attrs.epsilon < 0)
    return Support::No("fused residual RMS requires matching tensors, positive width and finite nonnegative epsilon");
  std::size_t elements = 0;
  if (!unary_detail::element_count(input, elements))
    return Support::No("fused residual RMS element count is out of range");
  const auto disjoint = unary_detail::Aliasing::Disjoint;
  auto support = unary_detail::validate_storage(input, residual, require_storage, disjoint);
  if (!support)
    return support;
  support = unary_detail::validate_storage(residual, input, require_storage, disjoint);
  if (!support || !args.weight)
    return support;
  const auto &weight = *args.weight;
  if (weight.ndim() != 1 || weight.size(0) != input.size(-1) || weight.dtype() != input.dtype())
    return Support::No("fused residual RMS weight must match width and dtype");
  support = unary_detail::validate_storage(weight, input, require_storage, disjoint);
  if (!support)
    return support;
  return unary_detail::validate_storage(weight, residual, require_storage, disjoint);
}
} // namespace infini::ops::rules
