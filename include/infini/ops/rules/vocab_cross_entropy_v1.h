#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>
#include <initializer_list>

namespace infini::ops::rules {
namespace vocab_detail {
inline bool matrix(const Tensor &logits) {
  const auto dtype = logits.dtype();
  return logits.ndim() == 2 && logits.size(1) > 0 &&
         (dtype == DataType::kFloat32 || dtype == DataType::kFloat16 ||
          dtype == DataType::kBFloat16);
}

inline bool rows(const Tensor &vector, const Tensor &logits, DataType dtype) {
  return vector.device() == logits.device() && vector.dtype() == dtype &&
         vector.ndim() == 1 && vector.size(0) == logits.size(0);
}

inline Support disjoint(const Tensor &out, std::initializer_list<const Tensor *> inputs,
                        bool storage) {
  for (const auto *input : inputs) {
    auto support = unary_detail::validate_storage(*input, out, storage,
                                                   unary_detail::Aliasing::Disjoint);
    if (!support) return support;
  }
  return Support::Yes();
}
} // namespace vocab_detail

template <unsigned Version, class Args, class Attrs>
Support vocab_cross_entropy(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  using namespace vocab_detail;
  constexpr auto f32 = DataType::kFloat32;
  if (!matrix(a.logits) || !rows(a.targets, a.logits, DataType::kInt64) ||
      !rows(a.loss, a.logits, f32) || !rows(a.row_max, a.logits, f32) ||
      !rows(a.inverse_sum, a.logits, f32))
    return Support::No("Vocabulary cross entropy metadata does not match its rows");
  auto support = disjoint(a.loss, {&a.logits, &a.targets}, storage);
  if (!support) return support;
  support = disjoint(a.row_max, {&a.logits, &a.targets, &a.loss}, storage);
  if (!support) return support;
  return disjoint(a.inverse_sum, {&a.logits, &a.targets, &a.loss, &a.row_max}, storage);
}

template <unsigned Version, class Args, class Attrs>
Support vocab_cross_entropy_backward(const Context &, const Args &a, const Attrs &,
                                     bool storage, bool) {
  static_assert(Version == 1);
  using namespace vocab_detail;
  constexpr auto f32 = DataType::kFloat32;
  if (!matrix(a.logits) || !rows(a.targets, a.logits, DataType::kInt64) ||
      !rows(a.row_max, a.logits, f32) || !rows(a.inverse_sum, a.logits, f32) ||
      !rows(a.grad_loss, a.logits, f32) || a.grad_logits.shape() != a.logits.shape() ||
      a.grad_logits.dtype() != a.logits.dtype() || a.grad_logits.device() != a.logits.device())
    return Support::No("Vocabulary cross entropy backward metadata does not match its rows");
  return disjoint(a.grad_logits, {&a.logits, &a.targets, &a.row_max, &a.inverse_sum, &a.grad_loss},
                  storage);
}
} // namespace infini::ops::rules
