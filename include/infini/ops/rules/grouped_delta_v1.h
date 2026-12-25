#pragma once
#include <infini/ops/rules/tensor_layout.h>
#include <cmath>

namespace infini::ops::rules {
namespace grouped_delta {
inline bool like(const Tensor &a, const Tensor &b) {
  return a.dtype() == b.dtype() && a.shape() == b.shape();
}
template <class Args>
bool grouped(const Args &a, float eps) {
  if (a.q.ndim() != 4 || a.v.ndim() != 4 || !std::isfinite(eps) || eps <= 0) return false;
  const auto b = a.q.size(0), t = a.q.size(1), h = a.q.size(2), d = a.q.size(3);
  const auto heads = a.v.size(2);
  return b && t && h && d && heads && heads % h == 0 &&
         a.q.dtype() == DataType::kBFloat16 && like(a.k, a.q) &&
         a.v.shape() == Tensor::Shape{b, t, heads, d} && a.v.dtype() == DataType::kBFloat16 &&
         a.g.shape() == Tensor::Shape{b, t, heads} && a.g.dtype() == DataType::kFloat32 &&
         like(a.beta, a.g);
}
} // namespace grouped_delta

template <unsigned Version, class Args, class Attrs>
Support grouped_gated_delta(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  if (!grouped_delta::grouped(a, v.eps) || !grouped_delta::like(a.out, a.v))
    return Support::No("grouped delta rule requires matching Q/K and a multiple of their heads for V and FP32 gates");
  return tensor_layout({&a.q, &a.k, &a.v, &a.g, &a.beta}, {&a.out}, storage);
}

template <unsigned Version, class Args, class Attrs>
Support grouped_gated_delta_backward(const Context &, const Args &a, const Attrs &v,
                                             bool storage, bool) {
  static_assert(Version == 1);
  using namespace grouped_delta;
  if (!grouped(a, v.eps) || !like(a.grad_out, a.v) || !like(a.dq, a.q) ||
      !like(a.dk, a.k) || !like(a.dv, a.v) || !like(a.dg, a.g) || !like(a.dbeta, a.beta))
    return Support::No("grouped delta rule gradients must match the corresponding primal tensors");
  return tensor_layout({&a.q, &a.k, &a.v, &a.g, &a.beta, &a.grad_out},
                         {&a.dq, &a.dk, &a.dv, &a.dg, &a.dbeta}, storage);
}
} // namespace infini::ops::rules
