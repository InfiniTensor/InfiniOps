#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support embedding_dense_backward(const Context &, const Args &a, const Attrs &attrs,
                                 bool storage, bool) {
  static_assert(Version == 1);
  const auto dtype = a.grad_output.dtype();
  if (a.grad_output.ndim() != 2 || a.grad_weight.ndim() != 2 || a.indices.ndim() != 1 ||
      a.grad_weight.size(0) == 0 || a.grad_weight.size(1) == 0 ||
      a.grad_output.size(0) != a.indices.size(0) ||
      a.grad_output.size(1) != a.grad_weight.size(1) ||
      (a.indices.dtype() != DataType::kInt64 && a.indices.dtype() != DataType::kInt32) ||
      (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) ||
      a.grad_weight.dtype() != dtype || a.grad_output.device() != a.grad_weight.device() ||
      a.indices.device() != a.grad_weight.device() || attrs.padding_idx < -1 ||
      (attrs.padding_idx >= 0 && std::uint64_t(attrs.padding_idx) >= a.grad_weight.size(0)))
    return Support::No("EmbeddingDenseBackward has invalid table, index or gradient metadata");
  if (!a.indices.numel())
    return unary_detail::validate_storage(a.grad_weight, a.grad_weight, storage,
                                          unary_detail::Aliasing::ExactInput);
  auto support = unary_detail::validate_storage(a.grad_output, a.grad_weight, storage,
                                                unary_detail::Aliasing::Disjoint);
  if (!support) return support;
  return unary_detail::validate_storage(a.indices, a.grad_weight, storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
