#pragma once
#include <routing/dense.h>
#include <cmath>
#include <limits>

namespace infini::ops::rules::routing {
inline bool floating(const Tensor &x) {
  return x.dtype() == DataType::kFloat32 || x.dtype() == DataType::kFloat16 ||
         x.dtype() == DataType::kBFloat16;
}
inline bool index(const Tensor &x) {
  return x.dtype() == DataType::kInt32 || x.dtype() == DataType::kInt64;
}
inline bool extent(const Tensor &x, std::initializer_list<int64_t> dims) {
  if (x.ndim() != dims.size()) return false;
  size_t i = 0;
  for (auto n : dims) if (n <= 0 || x.size(i++) != n) return false;
  return true;
}

template<unsigned Version, class A, class V>
Support validate_routed_sum(const Context &, const A &a, const V &, bool execution, bool) {
  const auto &x = a.values;
  if (x.ndim() != 3 || !floating(x) || !extent(a.out, {int64_t(x.size(0)), int64_t(x.size(2))}) ||
      a.out.dtype() != x.dtype() ||
      (a.ids && (!index(*a.ids) || !extent(*a.ids, {int64_t(x.size(0)), int64_t(x.size(1))}))) ||
      (a.mapping && (!a.ids || !index(*a.mapping) || a.mapping->ndim() != 1)))
    return Support::No("expected values[T,R,H], optional IDs[T,R], optional map[E] and out[T,H]");
  dense::Footprints f;
  f.read(x); f.read(a.ids); f.read(a.mapping); f.write(a.out);
  return f.check(execution);
}

template<unsigned Version, class A, class V>
Support validate_sample_from_uniform(const Context &, const A &a, const V &v, bool execution, bool) {
  if (a.logits.ndim() != 1 || !floating(a.logits) || !index(a.out) ||
      (a.out.ndim() != 0 && !extent(a.out, {1})) || v.top_k < 1 ||
      !(v.uniform >= 0 && v.uniform <= 1 && v.top_p >= 0 && v.top_p <= 1 &&
        std::isfinite(v.temperature) && v.temperature >= 0) ||
      (a.out.dtype() == DataType::kInt32 && a.logits.size(0) > INT32_MAX))
    return Support::No("expected a finite distribution, a unit-interval draw and one integer result");
  dense::Footprints f;
  f.read(a.logits); f.write(a.out);
  return f.check(execution);
}

template<unsigned Version, class A, class V>
Support validate_grouped_matmul_plan(const Context &, const A &a, const V &v, bool execution, bool) {
  const auto e = v.groups;
  if (e < 1 || e >= INT32_MAX || v.width <= 0 || v.width > INT32_MAX / (v.gated ? 2 : 1) ||
      v.depth <= 0 || v.depth > INT32_MAX || a.ids.ndim() != 2 || !index(a.ids) ||
      a.ids.size(0) <= 0 || a.ids.size(1) <= 0 || a.ids.size(0) > INT32_MAX / a.ids.size(1))
    return Support::No("group plan requires positive dimensions representable as int32");
  const int64_t n = a.ids.size(0) * a.ids.size(1);
  if (!extent(a.offsets,{e+1}) || !extent(a.first,{e,3}) || !extent(a.second,{e,3}) ||
      !extent(a.gather,{n}) || !extent(a.scatter,{n}) ||
      (a.aligned && (v.alignment < 1 || v.alignment > (INT32_MAX-n)/e+1 ||
                     !extent(*a.aligned,{e+1}) || a.aligned->dtype() != DataType::kInt32)))
    return Support::No("grouped matmul output capacity or alignment mismatch");
  dense::Footprints f;
  f.read(a.ids);
  for (auto t : {&a.offsets, &a.first, &a.second, &a.gather, &a.scatter}) {
    if (t->dtype() != DataType::kInt32) return Support::No("plan outputs must be int32");
    f.write(*t);
  }
  if (a.aligned) f.write(*a.aligned);
  return f.check(execution);
}

template<unsigned Version, class A, class V>
Support validate_routed_quantized_linear(const Context &, const A &a, const V &v, bool execution, bool) {
  const auto &x = a.input;
  if (x.ndim() != 2 || !floating(x) || a.packed.ndim() != 3 ||
      a.packed.dtype() != DataType::kUInt8 || a.scales.ndim() != 3 ||
      a.scales.dtype() != x.dtype() || v.routes < 1 || v.block_rows < 1 ||
      (v.bits != 4 && v.bits != 8))
    return Support::No("invalid quantized linear metadata");
  const int64_t t=x.size(0), k=x.size(1), e=a.packed.size(0), n=a.packed.size(1);
  const int64_t g=a.scales.size(2), p=8/v.bits;
  if (t<=0 || t>INT32_MAX/v.routes || k<=0 || k%p || g<=0 || k%g ||
      !extent(a.packed,{e,n,k/p}) || !extent(a.scales,{e,n,g}) ||
      !extent(a.out,{t,v.routes,n}) || a.out.dtype()!=x.dtype() ||
      (a.zeros && (n%p || !extent(*a.zeros,{e,n/p,g}) || a.zeros->dtype()!=DataType::kUInt8)) ||
      (a.weights && (!extent(*a.weights,{t,v.routes}) || a.weights->dtype()!=DataType::kFloat32)) ||
      !index(a.order) || !index(a.groups) || !index(a.count) ||
      a.order.ndim()!=1 || a.groups.ndim()!=1 || !extent(a.count,{1}) ||
      a.order.size(0)%v.block_rows || a.order.size(0)/v.block_rows != a.groups.size(0))
    return Support::No("inconsistent routes, packed values, scales or result");
  dense::Footprints f;
  f.read(x); f.read(a.packed); f.read(a.scales); f.read(a.zeros); f.read(a.weights);
  f.read(a.order); f.read(a.groups); f.read(a.count); f.write(a.out);
  return f.check(execution);
}
} // namespace infini::ops::rules::routing
