#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

#include <cmath>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support addmm(const Context &, const Args &args, const Attrs &attrs,
              bool require_storage, bool) {
  static_assert(Version == 1, "unsupported Addmm rule version");
  const auto &input = args.input;
  const auto &other = args.other;
  const auto &bias = args.bias;
  const auto &out = args.out;
  if (input.ndim() != 2 || other.ndim() != 2 || out.ndim() != 2 || bias.ndim() > 2)
    return Support::No("Addmm requires two matrices, a matrix output and rank-at-most-two bias");
  if (input.size(1) != other.size(0) || out.size(0) != input.size(0) ||
      out.size(1) != other.size(1))
    return Support::No("Addmm matrix dimensions do not match");
  for (std::size_t axis = 0; axis < bias.ndim(); ++axis) {
    const auto size = bias.size(axis);
    if (size != 1 && size != out.size(2 - bias.ndim() + axis))
      return Support::No("Addmm bias does not broadcast to the output");
  }
  if (!std::isfinite(attrs.alpha) || !std::isfinite(attrs.beta))
    return Support::No("Addmm coefficients must be finite");
  if (input.dtype() != other.dtype() || input.dtype() != bias.dtype() ||
      input.dtype() != out.dtype())
    return Support::No("Addmm requires matching storage dtypes");
  if (attrs.full_fp32 && out.dtype() != DataType::kFloat32)
    return Support::No("FullFp32 Addmm requires float32 storage");

  for (const auto *tensor : {&input, &other, &bias, &out}) {
    std::size_t count = 0;
    if (!unary_detail::element_count(*tensor, count))
      return Support::No("Addmm element count exceeds the addressable range");
    for (const auto stride : tensor->strides())
      if (stride < 0) return Support::No("Addmm strides must be nonnegative");
  }
  // Validate the output even when both inputs have zero-sized storage (K=0).
  auto valid = unary_detail::validate_storage(out, out, require_storage,
                                              unary_detail::Aliasing::ExactInput);
  if (!valid) return valid;
  for (const auto *tensor : {&input, &other, &bias}) {
    std::size_t count = 0;
    unary_detail::element_count(*tensor, count);
    // byte_span deliberately expects nonempty tensors. Empty matrices have
    // no storage range, including the valid K=0/nonempty-output case.
    if (!count) continue;
    valid = unary_detail::validate_storage(*tensor, out, require_storage,
                                           unary_detail::Aliasing::Disjoint);
    if (!valid) return valid;
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
