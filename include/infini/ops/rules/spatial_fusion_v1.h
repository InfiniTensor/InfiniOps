#pragma once
#include <infini/ops/rules/tensor_layout.h>
#include <cmath>
#include <limits>
#include <optional>

namespace infini::ops::rules {
namespace vision {
using D = DataType;
constexpr auto bf = D::kBFloat16;
constexpr auto fp = D::kFloat32;

inline const Tensor *ptr(const std::optional<Tensor> &x) { return x ? &*x : nullptr; }
inline bool rank(const Tensor &x, size_t n, D d = bf) {
  if (x.ndim() != n || x.dtype() != d) return false;
  size_t bound = std::numeric_limits<int64_t>::max();
  for (auto s : x.shape()) {
    if (!s || s > bound) return false;
    bound /= s;
  }
  return true;
}
template<class Shape = Tensor::Shape>
inline bool dims(const Tensor &x, const Shape &s, D d = bf) {
  return x.dtype() == d && x.shape() == s;
}
template<class Shape = Tensor::Shape>
inline bool opt(const std::optional<Tensor> &x, const Shape &s) {
  return !x || dims(*x, s);
}
inline bool patch(const Tensor &x, const Tensor &w, const Tensor &y) {
  if (!rank(y, 2)) return false;
  if (rank(x, 2) && rank(w, 5))
    return x.size(1) == w.size(1)*w.size(2)*w.size(3)*w.size(4) &&
           dims(y, {x.size(0), w.size(0)});
  return rank(x, 4) && rank(w, 4) && x.size(1) == w.size(1) &&
         x.size(2)%w.size(2) == 0 && x.size(3)%w.size(3) == 0 &&
         dims(y, {x.size(0)*(x.size(2)/w.size(2))*(x.size(3)/w.size(3)), w.size(0)});
}

template<class V>
bool grid(const Tensor &x, const V &v, int k) {
  return rank(x, 2) && std::isfinite(v.eps) && v.eps > 0 && v.grid.size() == 2 &&
         v.grid[0] > 0 && v.grid[1] > 0 && v.grid[0]%k == 0 && v.grid[1]%k == 0 &&
         x.size(0)%v.grid[0] == 0 && x.size(0)/v.grid[0] == static_cast<size_t>(v.grid[1]);
}
template<class A, class V>
bool merge(const A &a, const V &v, const Tensor &y) {
  if (!grid(a.x, v, 2) || (v.order != 0 && v.order != 1) || (v.norm != 0 && v.norm != 1))
    return false;
  const auto p = a.x.size(0), c = a.x.size(1), l = v.norm ? p : p/4;
  return dims(y, {p/4, 4*c}) && dims(a.w, {v.norm ? c : 4*c}) &&
         dims(a.mean, {l}, fp) && dims(a.rstd, {l}, fp);
}
template<class A, class V>
bool lookup(const A &a, const V &v, const Tensor &y) {
  return rank(y, 2) && dims(a.ids, {y.size(0)}, D::kInt64) && rank(a.pos, 1, D::kInt32) &&
         a.pos.size(0) <= y.size(0) && v.padding_idx >= -1 && std::isfinite(v.scale);
}
template<class A, class V>
bool pool(const A &a, const V &v, const Tensor &x, const Tensor &y) {
  return grid(x, v, 4) && dims(a.w, {x.size(1)}) && dims(y, {x.size(0)/16, x.size(1)}) &&
         dims(a.pooled, y.shape()) && dims(a.r, {x.size(0)/16}, fp);
}
} // namespace vision

template<unsigned Version, class A, class V>
Support patch_projection(const Context &, const A &a, const V &, bool storage, bool) {
  static_assert(Version == 1);
  if (!vision::patch(a.x, a.w, a.y) || !vision::opt(a.bias, {a.w.size(0)}))
    return Support::No("expected grid-aligned NCHW or prepacked patches with matching weights");
  return tensor_layout({&a.x, &a.w, vision::ptr(a.bias)}, {&a.y}, storage);
}

template<unsigned Version, class A, class V>
Support patch_projection_backward(const Context &, const A &a, const V &, bool storage, bool) {
  static_assert(Version == 1);
  using namespace vision;
  if (!patch(a.x, a.w, a.dy) || !opt(a.dx, a.x.shape()) || !opt(a.dw, a.w.shape()) ||
      !opt(a.dbias, {a.w.size(0)}) || !(a.dx || a.dw || a.dbias))
    return Support::No("invalid patch projection gradients");
  return tensor_layout({&a.dy, &a.x, &a.w}, {ptr(a.dx), ptr(a.dw), ptr(a.dbias)}, storage);
}

template<unsigned Version, class A, class V>
Support patch_merge_norm(const Context &, const A &a, const V &v, bool storage, bool) {
  static_assert(Version == 1);
  if (!vision::merge(a, v, a.y) || !vision::dims(a.bias, a.w.shape()))
    return Support::No("invalid 2x2 patch merge or layer norm statistics");
  return tensor_layout({&a.x, &a.w, &a.bias}, {&a.y, &a.mean, &a.rstd}, storage);
}

template<unsigned Version, class A, class V>
Support patch_merge_norm_backward(const Context &, const A &a, const V &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace vision;
  if (!merge(a, v, a.dy) || !dims(a.dx, a.x.shape()) ||
      !opt(a.dw, a.w.shape()) || !opt(a.dbias, a.w.shape()))
    return Support::No("invalid merge norm gradients");
  return tensor_layout({&a.dy, &a.x, &a.w, &a.mean, &a.rstd}, {&a.dx, ptr(a.dw), ptr(a.dbias)}, storage);
}

template<unsigned Version, class A, class V>
Support embedding_replace(const Context &, const A &a, const V &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace vision;
  if (!lookup(a, v, a.y) || !rank(a.table, 2) || a.table.size(1) != a.y.size(1) ||
      v.padding_idx >= static_cast<int64_t>(a.table.size(0)) ||
      !dims(a.updates, {a.pos.size(0), a.y.size(1)}))
    return Support::No("invalid multimodal embedding shapes or attributes");
  return tensor_layout({&a.ids, &a.table, &a.updates, &a.pos}, {&a.y}, storage);
}

template<unsigned Version, class A, class V>
Support embedding_replace_backward(const Context &, const A &a, const V &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace vision;
  if (!lookup(a, v, a.dy) || !(a.dtable || a.dupdates) ||
      !opt(a.dupdates, {a.pos.size(0), a.dy.size(1)}) ||
      (a.dtable && (!rank(*a.dtable, 2) || a.dtable->size(1) != a.dy.size(1) ||
                     v.padding_idx >= static_cast<int64_t>(a.dtable->size(0)))))
    return Support::No("invalid multimodal embedding gradients");
  return tensor_layout({&a.dy, &a.ids, &a.pos}, {ptr(a.dtable), ptr(a.dupdates)}, storage);
}

template<unsigned Version, class A, class V>
Support pool_rms_norm(const Context &, const A &a, const V &v, bool storage, bool) {
  static_assert(Version == 1);
  if (!vision::pool(a, v, a.x, a.y)) return Support::No("invalid spatial pool or RMSNorm shapes");
  return tensor_layout({&a.x, &a.w}, {&a.y, &a.pooled, &a.r}, storage);
}

template<unsigned Version, class A, class V>
Support pool_rms_norm_backward(const Context &, const A &a, const V &v, bool storage, bool) {
  static_assert(Version == 1);
  if (!vision::pool(a, v, a.dx, a.dy) || !vision::opt(a.dw, a.w.shape()))
    return Support::No("invalid spatial pool RMSNorm gradients");
  return tensor_layout({&a.dy, &a.pooled, &a.w, &a.r}, {&a.dx, vision::ptr(a.dw)}, storage);
}
} // namespace infini::ops::rules
