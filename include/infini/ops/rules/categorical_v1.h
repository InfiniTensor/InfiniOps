#pragma once
#include <infini/ops/rules/tensor_layout.h>
#include <cmath>
#include <limits>

namespace infini::ops::rules {
namespace categorical_detail {
inline bool valid(const Tensor &logp, const Tensor &indices, float temperature) {
  return logp.ndim() == 1 && logp.size(0) > 0 &&
         logp.size(0) <= std::numeric_limits<int32_t>::max() &&
         logp.dtype() == DataType::kFloat32 && indices.ndim() == 1 &&
         indices.size(0) > 0 && indices.dtype() == DataType::kInt32 &&
         std::isfinite(temperature) && temperature > 0;
}
} // namespace categorical_detail

template<unsigned Version, class Args, class Attrs>
Support categorical_sample(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  if (!categorical_detail::valid(a.logp, a.indices, v.temperature) ||
      a.logits.shape() != a.logp.shape() || a.logits.dtype() != DataType::kFloat32 ||
      a.uniforms.shape() != Tensor::Shape{a.indices.size(0), a.logp.size(0)} ||
      a.uniforms.dtype() != DataType::kFloat32)
    return Support::No("expected FP32 logits[K], uniforms[N,K] and a positive temperature");
  return tensor_layout({&a.logits, &a.uniforms}, {&a.indices, &a.logp}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support indexed_log_softmax_backward(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  if (!categorical_detail::valid(a.logp, a.indices, v.temperature) ||
      a.dlogits.shape() != a.logp.shape() || a.dlogits.dtype() != DataType::kFloat32 ||
      a.dy.shape() != a.indices.shape() || a.dy.dtype() != DataType::kFloat32)
    return Support::No("expected FP32 gradients[N], Int32 indices[N] and FP32 log probabilities[K]");
  return tensor_layout({&a.dy, &a.indices, &a.logp}, {&a.dlogits}, storage);
}
} // namespace infini::ops::rules
