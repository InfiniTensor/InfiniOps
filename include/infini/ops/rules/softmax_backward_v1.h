#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support softmax_backward(const Context &, const Args &args, const Attrs &attrs,
                         bool require_storage, bool) {
  static_assert(Version == 1);
  const auto &grad = args.grad_output;
  const auto &probabilities = args.output;
  const auto &result = args.grad_input;
  const auto rank = static_cast<int64_t>(probabilities.ndim());
  if (!rank || attrs.dim < -rank || attrs.dim >= rank)
    return Support::No("SoftmaxBackward axis is out of range");
  if (grad.shape() != probabilities.shape() || grad.shape() != result.shape() ||
      grad.dtype() != probabilities.dtype() || grad.dtype() != result.dtype())
    return Support::No("SoftmaxBackward requires the same shape and dtype for all tensors");
  const auto dtype = grad.dtype();
  if (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 &&
      dtype != DataType::kFloat32 && dtype != DataType::kFloat64)
    return Support::No("SoftmaxBackward requires floating-point tensors");
  auto support = unary_detail::validate_storage(grad, result, require_storage,
                                                unary_detail::Aliasing::Disjoint);
  if (!support) return support;
  return unary_detail::validate_storage(probabilities, result, require_storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
