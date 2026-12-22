#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
namespace delta_zero {

template<class Args>
Support validate(const Args &a) {
  const auto &q = a.q, &v = a.v;
  if (q.ndim()!=4 || v.ndim()!=4 || !q.size(0) || !q.size(1) ||
      !q.size(2) || !q.size(3) || !v.size(3) || q.shape()!=a.k.shape() ||
      v.size(0)!=q.size(0) || v.size(1)!=q.size(1) || v.size(2)!=q.size(2) ||
      a.g.shape()!=Tensor::Shape{q.size(0),q.size(1),q.size(2)} || a.beta.shape()!=a.g.shape())
    return Support::No("zero-state delta rule expects positive BTHD data and BTH gates");
  if ((q.dtype()!=DataType::kBFloat16 && q.dtype()!=DataType::kFloat32) ||
      a.k.dtype()!=q.dtype() || v.dtype()!=q.dtype() ||
      a.g.dtype()!=DataType::kFloat32 || a.beta.dtype()!=DataType::kFloat32)
    return Support::No("zero-state delta rule expects common data type and FP32 gates");
  return Support::Yes();
}

inline bool matches(const Tensor &a, const Tensor &b) {
  return a.dtype()==b.dtype() && a.shape()==b.shape();
}

inline Support check(const Context &ctx, std::initializer_list<const Tensor *> inputs,
                     std::initializer_list<const Tensor *> outputs, bool storage) {
  for (const auto *y : outputs) {
    if (y->device()!=ctx.device) return Support::No("output device mismatch");
    for (const auto *x : inputs) {
      if (x->device()!=ctx.device) return Support::No("input device mismatch");
      auto ok = unary_detail::validate_storage(*x,*y,storage,unary_detail::Aliasing::Disjoint);
      if (!ok) return ok;
    }
    for (const auto *z : outputs) {
      if (z==y) break;
      auto ok = unary_detail::validate_storage(*z,*y,storage,unary_detail::Aliasing::Disjoint);
      if (!ok) return ok;
    }
  }
  return Support::Yes();
}
} // namespace delta_zero

template<unsigned Version, class Args, class Attrs>
Support gated_delta_rule(const Context &ctx, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version==1);
  auto ok = delta_zero::validate(a);
  if (!ok) return ok;
  if (!delta_zero::matches(a.out,a.v)) return Support::No("output must match V");
  return delta_zero::check(ctx,{&a.q,&a.k,&a.v,&a.g,&a.beta},{&a.out},storage);
}

template<unsigned Version, class Args, class Attrs>
Support gated_delta_rule_backward(const Context &ctx, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version==1);
  auto ok = delta_zero::validate(a);
  if (!ok) return ok;
  if (!delta_zero::matches(a.grad_out,a.v) || !delta_zero::matches(a.dq,a.q) ||
      !delta_zero::matches(a.dk,a.k) || !delta_zero::matches(a.dv,a.v) ||
      !delta_zero::matches(a.dg,a.g) || !delta_zero::matches(a.dbeta,a.beta))
    return Support::No("delta rule gradient metadata does not match primal");
  return delta_zero::check(ctx,{&a.q,&a.k,&a.v,&a.g,&a.beta,&a.grad_out},
                           {&a.dq,&a.dk,&a.dv,&a.dg,&a.dbeta},storage);
}
} // namespace infini::ops::rules
