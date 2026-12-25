#pragma once

#include <infini/ops/detail/dtype.h>
#include <infini/ops/rules/tensor_layout.h>
#include <infini/ops/rules/unary_pointwise_v1.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace infini::ops::rules {
namespace head_detail {
inline constexpr auto bf = DataType::kBFloat16;
inline constexpr auto fp = DataType::kFloat32;
inline constexpr auto idx = DataType::kInt64;

template<class Shape = Tensor::Shape>
inline bool typed(const Tensor &t, DataType dtype, const Shape &shape) {
  return t.dtype() == dtype && t.shape() == shape;
}

inline bool projection(const Tensor &x, const Tensor &w) {
  return x.ndim() == 2 && w.ndim() == 2 && x.dtype() == bf && w.dtype() == bf &&
         x.size(0) && x.size(1) && w.size(0) && x.size(1) == w.size(1);
}

template<class A>
bool linear_ce(const A &a) {
  if (!projection(a.x, a.w)) return false;
  const auto n = a.x.size(0);
  return typed(a.target, idx, {n}) && typed(a.row_max, fp, {n}) &&
         typed(a.inverse_sum, fp, {n});
}

template<class A>
bool candidates(const A &a) {
  return projection(a.x, a.w) &&
         a.ids.ndim() == 1 && a.ids.dtype() == idx && a.ids.size(0) > 0 &&
         a.ids.size(0) <= a.w.size(0);
}

template<class A>
bool low_rank(const A &a) {
  return projection(a.x, a.w) && a.a.ndim() == 2 && a.a.size(0) > 0 &&
         a.a.dtype() == bf && a.a.size(1) == a.x.size(1) &&
         typed(a.b0, bf, {a.w.size(0), a.a.size(0)}) &&
         typed(a.z, bf, {a.x.size(0), a.a.size(0)});
}

} // namespace head_detail

template<unsigned Version, class Args, class Attrs>
Support linear_cross_entropy(const Context &, const Args &a, const Attrs &,
                                      bool storage, bool) {
  static_assert(Version == 1);
  using namespace head_detail;
  if (!linear_ce(a) || !typed(a.loss, fp, {a.x.size(0)}))
    return Support::No("expected BF16 projection with one Int64 label and FP32 statistics per row");
  return tensor_layout({&a.x, &a.w, &a.target}, {&a.loss, &a.row_max, &a.inverse_sum}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support linear_cross_entropy_backward(const Context &, const Args &a, const Attrs &,
                                               bool storage, bool) {
  static_assert(Version == 1);
  using namespace head_detail;
  if (!linear_ce(a) || !typed(a.dloss, fp, {a.x.size(0)}) ||
      !typed(a.dx, bf, a.x.shape()) || (a.dw && !typed(*a.dw, bf, a.w.shape())))
    return Support::No("linear CE gradient does not match its projection or saved statistics");
  return tensor_layout({&a.x, &a.w, &a.target, &a.row_max, &a.inverse_sum, &a.dloss},
                         {&a.dx, a.dw ? &*a.dw : nullptr}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support indexed_linear(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  using namespace head_detail;
  if (!candidates(a) || !typed(a.scores, fp, {a.x.size(0), a.ids.size(0)}))
    return Support::No("indexed projection expects scores[N,K] for x[N,H] and ids[K]");
  return tensor_layout({&a.x, &a.w, &a.ids}, {&a.scores}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support indexed_linear_backward(const Context &, const Args &a, const Attrs &,
                                        bool storage, bool) {
  static_assert(Version == 1);
  using namespace head_detail;
  if (!candidates(a) || !typed(a.dscores, fp, {a.x.size(0), a.ids.size(0)}) ||
      !typed(a.dx, bf, a.x.shape()) ||
      (a.dw_rows && !typed(*a.dw_rows, bf, {a.ids.size(0), a.x.size(1)})))
    return Support::No("candidate gradients require one row per selected ID");
  return tensor_layout({&a.dscores, &a.x, &a.w, &a.ids},
                         {&a.dx, a.dw_rows ? &*a.dw_rows : nullptr}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support lora_linear(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace head_detail;
  if (!low_rank(a) || !std::isfinite(v.scale) ||
      !typed(a.y, bf, {a.x.size(0), a.w.size(0)}))
    return Support::No("LoRA requires compatible BF16 projections, positive rank and finite scale");
  return tensor_layout({&a.x, &a.w, &a.a, &a.b0}, {&a.y, &a.z}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support lora_linear_backward(const Context &, const Args &a, const Attrs &v,
                                     bool storage, bool) {
  static_assert(Version == 1);
  using namespace head_detail;
  if (!low_rank(a) || !std::isfinite(v.scale) ||
      !typed(a.dy, bf, {a.x.size(0), a.w.size(0)}) ||
      !typed(a.da, bf, a.a.shape()) || !typed(a.db0, bf, a.b0.shape()) ||
      (a.dx && !typed(*a.dx, bf, a.x.shape())))
    return Support::No("LoRA gradients do not match the BF16 low-rank projection");
  return tensor_layout({&a.dy, &a.x, &a.w, &a.a, &a.b0, &a.z},
                         {a.dx ? &*a.dx : nullptr, &a.da, &a.db0}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support multi_tensor_adamw_cast(const Context &, const Args &a, const Attrs &v,
                               bool storage, bool) {
  static_assert(Version == 1);
  using namespace head_detail;
  const auto n = a.grad.size();
  if (!n || n != a.master.size() || n != a.m.size() || n != a.v.size() ||
      n != a.step.size() || n != a.param.size())
    return Support::No("AdamW tensor lists must have the same nonzero length");
  if (!(v.lr >= 0 && v.wd >= 0 && v.eps > 0 && v.beta1 >= 0 && v.beta1 < 1 &&
        v.beta2 >= 0 && v.beta2 < 1 && std::isfinite(float(v.lr)) &&
        std::isfinite(float(v.wd)) && std::isfinite(float(v.lr * v.wd)) &&
        std::isfinite(float(v.eps)) && float(v.eps) > 0))
    return Support::No("invalid AdamW coefficients");
  // A sorted interval sweep also rejects duplicate gradients across entries.
  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> spans;
  for (std::size_t j = 0; j < n; ++j) {
    if (a.grad[j].dtype() != bf || a.master[j].dtype() != fp || a.m[j].dtype() != fp ||
        a.v[j].dtype() != fp || !typed(a.step[j], idx, {}) || a.param[j].dtype() != bf)
      return Support::No("AdamW expects BF16 gradient and parameter, FP32 state, Int64 step");
    std::size_t count = 0;
    if (!unary_detail::element_count(a.grad[j], count) || !count)
      return Support::No("AdamW requires nonempty active shards");
    for (const auto *t : {&a.grad[j], &a.master[j], &a.m[j], &a.v[j], &a.step[j], &a.param[j]}) {
      std::size_t numel = 0;
      if (!unary_detail::element_count(*t, numel) || !t->IsContiguous() ||
          (t != &a.step[j] && numel != count))
        return Support::No("AdamW shard element counts must agree and storage must be contiguous");
      auto ok = unary_detail::validate_storage(*t, *t, storage, unary_detail::Aliasing::ExactInput);
      if (!ok) return ok;
      if (t->data()) {
        const auto begin = reinterpret_cast<std::uintptr_t>(t->data());
        spans.emplace_back(begin, begin + numel * t->element_size());
      }
    }
  }
  std::sort(spans.begin(), spans.end());
  for (std::size_t j = 1; j < spans.size(); ++j)
    if (spans[j - 1].second > spans[j].first)
      return Support::No("AdamW entries must not share storage");
  return Support::Yes();
}
} // namespace infini::ops::rules
