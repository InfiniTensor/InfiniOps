#pragma once
#include <infini/ops/rules/functional_geometry.h>

namespace infini::ops::rules::functional_metadata {
inline bool categories(const Tensor &x, const Tensor &target) {
  if (!x.ndim())
    return false;
  if (x.shape() == target.shape())
    return floating(target);
  return reduce(x, target, std::int64_t(x.ndim() == 1 ? 0 : 1), false) &&
         (target.dtype() == DataType::kInt64 || target.dtype() == DataType::kUInt8);
}
inline bool quantiles(const Tensor &x, const Tensor &out, Dim dim, bool keep, const Tensor *q) {
  if (!q || !q->ndim())
    return reduce(x, out, dim, keep);
  if (q->ndim() != 1 || (dim && !axis(x, *dim)))
    return false;
  Sizes s{q->size(0)};
  for (std::size_t i = 0; i < x.ndim(); ++i) {
    if (dim && normalize(x, *dim) != i)
      s.push_back(x.size(i));
    else if (keep)
      s.push_back(1);
  }
  return matches(out, s);
}
inline bool gradient(const Tensor &x, const Tensors &ys, const Axes &dims, std::int64_t order) {
  Sizes axes;
  if ((order != 1 && order != 2) || !positions(x.ndim(), dims, axes) || ys.size() != axes.size())
    return false;
  for (auto i : axes)
    if (x.size(i) <= static_cast<std::size_t>(order))
      return false;
  for (auto &y : ys)
    if (y.shape() != x.shape())
      return false;
  return true;
}
inline bool histogram(const Tensor &counts, const Tensor &edges, std::int64_t bins) {
  return bins > 0 && exactly(counts, {std::size_t(bins)}) && exactly(edges, {std::size_t(bins) + 1});
}
inline bool histogram(const Tensor &counts, const Tensor &edges, const Tensor &bins) {
  return bins.ndim() == 1 && bins.size(0) > 1 && exactly(counts, {bins.size(0) - 1}) &&
         edges.shape() == bins.shape();
}
inline bool difference(const Tensor &x, const Tensor &y, std::int64_t dim, std::int64_t count,
                       const Maybe &prefix, const Maybe &suffix) {
  if (!x.ndim() || !axis(x, dim) || count < 0)
    return false;
  if (!count)
    return x.shape() == y.shape();
  auto s = sizes(x);
  auto axis_index = normalize(x, dim);
  for (auto *p : {&prefix, &suffix}) {
    if (!*p)
      continue;
    auto v = sizes(**p);
    if (v.size() != s.size())
      return false;
    auto n = v[axis_index];
    v[axis_index] = s[axis_index];
    if (v != s || !add(s[axis_index], n))
      return false;
  }
  auto &n = s[axis_index];
  n = n > std::size_t(count) ? n - count : 0;
  return matches(y, s);
}
// Sum a clipped arithmetic progression in constant time, even for very
// large dimensions. Upper-triangle counts are the transposed lower counts.
inline bool triangle(const Tensor &y, std::int64_t rows, std::int64_t cols, std::int64_t offset,
                     bool upper) {
  if (rows < 0 || cols < 0)
    return false;
  if (upper)
    std::swap(rows, cols);
  std::size_t m = rows, n = cols, first = 1;
  auto shift = offset < 0 ? 0 - std::size_t(offset) : std::size_t(offset);
  if ((offset < 0) != upper)
    m -= std::min(m, shift);
  else
    first += shift;
  auto ramp = first < n ? std::min(n - first, m) : 0;
  std::size_t total = m - ramp;
  if (!multiply(total, n))
    return false;
  if (ramp) {
    auto ends = 2 * first + ramp - 1;
    if (ramp % 2)
      ends /= 2;
    else
      ramp /= 2;
    if (!multiply(ends, ramp) || !add(total, ends))
      return false;
  }
  return exactly(y, {2, total});
}
} // namespace infini::ops::rules::functional_metadata
