#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
#include <cmath>

namespace infini::ops::rules {
namespace gate_detail {
template<class Attrs>
bool parameters(const Attrs &attrs) {
  const auto beta = static_cast<float>(attrs.beta);
  return beta > 0 && std::isfinite(beta) && std::isfinite(static_cast<float>(attrs.threshold));
}
template<class Args>
Support gradients(const Args &a, bool storage) {
  const auto dtype = a.input.dtype();
  if ((dtype != DataType::kFloat32 && dtype != DataType::kBFloat16) ||
      a.grad_output.dtype() != dtype || a.grad_input.dtype() != dtype ||
      a.grad_output.shape() != a.input.shape() || a.grad_input.shape() != a.input.shape())
    return Support::No("Gate backward requires equal shapes and matching FP32 or BF16 dtypes");
  auto support = unary_detail::validate_storage(a.input, a.grad_input, storage,
                                                unary_detail::Aliasing::Disjoint);
  if (!support) return support;
  return unary_detail::validate_storage(a.grad_output, a.grad_input, storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace gate_detail

template<unsigned Version, class Args, class Attrs>
Support sigmoid_backward(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  return gate_detail::gradients(a, storage);
}

template<unsigned Version, class Args, class Attrs>
Support softplus(const Context &ctx, const Args &a, const Attrs &attrs, bool storage, bool) {
  static_assert(Version == 1);
  if (!gate_detail::parameters(attrs) ||
      (a.input.dtype() != DataType::kFloat32 && a.input.dtype() != DataType::kBFloat16))
    return Support::No("Softplus requires FP32 or BF16 and finite parameters with beta > 0");
  return unary_pointwise<Version>(ctx, a, attrs, storage, false);
}

template<unsigned Version, class Args, class Attrs>
Support softplus_backward(const Context &, const Args &a, const Attrs &attrs, bool storage, bool) {
  static_assert(Version == 1);
  if (!gate_detail::parameters(attrs))
    return Support::No("Softplus backward requires finite parameters with beta > 0");
  return gate_detail::gradients(a, storage);
}
} // namespace infini::ops::rules
