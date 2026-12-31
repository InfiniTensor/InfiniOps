#pragma once
#include <infini/ops/rules/functional_geometry.h>
namespace infini::ops::rules::functional_metadata {
inline bool recurrent(const Tensor &x, const Tensor &h, const Tensor &out, const Tensor &next,
                      std::int64_t layers, bool both, bool batch_first, const Tensor *) {
  if (x.ndim() != 3 || h.ndim() != 3 || h.shape() != next.shape() || layers <= 0)
    return false;
  std::size_t count = layers, width = h.size(2);
  if (both && (!multiply(count, 2) || !multiply(width, 2)))
    return false;
  return h.size(0) == count && h.size(1) == x.size(!batch_first) &&
         exactly(out, {x.size(0), x.size(1), width});
}
inline bool recurrent(const Tensor &x, const Tensors &h, const Tensor &out, const Tensor &next,
                      std::int64_t layers, bool both, bool batch_first, const Tensor *cell) {
  return cell && h.size() == 2 && h[1].shape() == cell->shape() && h[1].ndim() == 3 &&
         recurrent(x, h[0], out, next, layers, both, batch_first, nullptr) &&
         cell->size(0) == next.size(0) && cell->size(1) == next.size(1);
}
inline bool cell(const Tensor &x, const Tensor &h, const Tensor &wi, const Tensor &wh, const Tensor &out,
                 std::size_t gates, const Tensor *) {
  if (x.ndim() != 2 || h.ndim() != 2 || x.size(0) != h.size(0))
    return false;
  auto width = h.size(1);
  return multiply(width, gates) && exactly(wi, {width, x.size(1)}) && exactly(wh, {width, h.size(1)}) &&
         h.shape() == out.shape();
}
inline bool cell(const Tensor &x, const Tensors &h, const Tensor &wi, const Tensor &wh, const Tensor &out,
                 std::size_t gates, const Tensor *c) {
  return c && h.size() == 2 && h[0].shape() == h[1].shape() && c->shape() == h[1].shape() &&
         cell(x, h[0], wi, wh, out, gates, nullptr);
}
inline bool attention(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &out, bool grouped,
                      const Tensor *scores) {
  if (q.ndim() < 2 || k.ndim() < 2 || v.ndim() < 2)
    return false;
  auto a = sizes(q), b = sizes(k), c = sizes(v);
  if (a.back() != b.back())
    return false;
  auto width = c.back();
  a.pop_back();
  b.pop_back();
  c.pop_back();
  auto source = b.back(), target = a.back();
  if (source != c.back())
    return false;
  a.pop_back();
  b.pop_back();
  c.pop_back();
  if (grouped) {
    if (a.empty() || b.empty() || c.empty() || !b.back() || !c.back() || a.back() % b.back() ||
        a.back() % c.back())
      return false;
    b.back() = c.back() = a.back();
  }
  if (!merge(a, b) || !merge(a, c))
    return false;
  a.push_back(target);
  a.push_back(width);
  if (!matches(out, a))
    return false;
  a.back() = source;
  return !scores || matches(*scores, a);
}
inline bool heads(const Tensor &x, const Tensor &bias, std::int64_t count, const Tensor &y) {
  if (count <= 0 || x.ndim() != 3 || !exactly(bias, {x.size(2)}) || x.size(2) % 3 ||
      (x.size(2) / 3) % count)
    return false;
  return exactly(y, {x.size(0), std::size_t(count), x.size(1), x.size(2) / 3 / count});
}
inline bool except_axis(const Tensor &x, const Tensor &out, std::int64_t dim) {
  if (dim == -1)
    return !out.ndim();
  if (!x.ndim() || !axis(x, dim))
    return false;
  Sizes s(x.ndim(), 1);
  auto d = normalize(x, dim);
  s[d] = x.size(d);
  return matches(out, s);
}
inline bool group_statistics(const Tensor &x, const Tensor &out, const Tensor &a, const Tensor &b,
                             std::int64_t n, std::int64_t c, std::int64_t inner, std::int64_t groups,
                             bool backward) {
  if (x.ndim() < 2 || !extent(n, x.size(0)) || !extent(c, x.size(1)) || groups <= 0 || c % groups ||
      x.shape() != out.shape() || a.shape() != b.shape())
    return false;
  std::size_t spatial = 1;
  for (std::size_t i = 2; i < x.ndim(); ++i)
    if (!multiply(spatial, x.size(i)))
      return false;
  return extent(inner, spatial) &&
         (backward ? exactly(a, {x.size(1)}) : exactly(a, {x.size(0), std::size_t(groups)}));
}
inline bool batch_statistics(const Tensor &x, const Tensor &out, const Tensor &a, const Tensor &b,
                             const Tensor &mean, const Tensor &var, const Tensor &new_mean,
                             const Tensor &new_var, const Tensor *reserve) {
  return x.ndim() >= 2 && out.shape() == x.shape() && exactly(mean, {x.size(1)}) &&
         var.shape() == mean.shape() && new_mean.shape() == mean.shape() &&
         new_var.shape() == var.shape() && a.shape() == b.shape() &&
         (a.shape() == mean.shape() || exactly(a, {0})) && (!reserve || reserve->ndim() == 1);
}
} // namespace infini::ops::rules::functional_metadata
