#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support gelu_backward(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  const auto dtype = a.input.dtype();
  if ((dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) ||
      a.grad_output.dtype() != dtype || a.grad_input.dtype() != dtype ||
      a.grad_output.shape() != a.input.shape() || a.grad_input.shape() != a.input.shape())
    return Support::No("GeluBackward requires equal shapes and floating dtypes");
  auto support = unary_detail::validate_storage(a.input, a.grad_input, storage,
                                                unary_detail::Aliasing::Disjoint);
  if (!support) return support;
  return unary_detail::validate_storage(a.grad_output, a.grad_input, storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
