#pragma once
#include <infini/ops/rules/functional_geometry.h>

namespace infini::ops::rules::functional_metadata {
inline bool samples(const Tensor &x, const Tensor &y, std::int64_t count, bool replace) {
  if (!floating(x) || (x.ndim() != 1 && x.ndim() != 2) || count <= 0)
    return false;
  const auto classes = x.size(x.ndim() - 1);
  return classes && (replace || static_cast<std::uint64_t>(count) <= classes) && y.ndim() == x.ndim() &&
         extent(count, y.size(y.ndim() - 1)) && (x.ndim() == 1 || x.size(0) == y.size(0));
}

// Cardinality is data dependent. Every extent surrounding it remains exact.
inline bool selected(const Tensor &x, const Tensor &mask, const Tensor &y) {
  auto s = sizes(x);
  if (!detail::is_boolean_dtype(mask.dtype()) || !merge(s, sizes(mask)) || y.ndim() != 1)
    return false;
  std::size_t n = 1;
  for (auto d : s)
    if (!multiply(n, d))
      return false;
  return y.size(0) <= n;
}
inline bool where_indices(const Tensor &x, const Tensors &ys) {
  std::size_t count;
  if (!detail::is_boolean_dtype(x.dtype()) || ys.size() != std::max<std::size_t>(1, x.ndim()) ||
      !unary_detail::element_count(x, count))
    return false;
  for (auto &y : ys)
    if (y.ndim() != 1 || y.size(0) > count || y.size(0) != ys.front().size(0))
      return false;
  return true;
}
inline bool distinct(const Tensor &x, Dim dim, const Tensor &values, bool inverse, const Tensor &ids,
                     bool counts, const Tensor &freq) {
  std::size_t total, n;
  if (dim) {
    if (!x.ndim() || !axis(x, *dim) || values.ndim() != x.ndim())
      return false;
    auto d = normalize(x, *dim);
    auto expected = sizes(x);
    total = expected[d];
    n = expected[d] = values.size(d);
    if (!matches(values, expected))
      return false;
  } else {
    if (values.ndim() != 1 || !unary_detail::element_count(x, total))
      return false;
    n = values.size(0);
  }
  // Some dimension-wise overloads materialize both auxiliaries even when disabled.
  const bool valid_ids = dim ? exactly(ids, {total}) : ids.shape() == x.shape();
  return n <= total && (!total || n) && (inverse ? valid_ids : exactly(ids, {0}) || (dim && valid_ids)) &&
         (counts ? exactly(freq, {n}) : exactly(freq, {0}) || (dim && exactly(freq, {n})));
}
inline bool repeated(const Tensor &x, const Tensor &out, Dim dim, Dim length, const Tensor *counts,
                     std::int64_t repeat) {
  std::size_t n, axis_len;
  if (dim) {
    if (!x.ndim() || !axis(x, *dim) || out.ndim() != x.ndim())
      return false;
    const auto d = normalize(x, *dim);
    for (std::size_t i = 0; i < x.ndim(); ++i)
      if (i != d && out.size(i) != x.size(i))
        return false;
    n = x.size(d);
    axis_len = out.size(d);
  } else {
    if (out.ndim() != 1 || !unary_detail::element_count(x, n))
      return false;
    axis_len = out.size(0);
  }
  if (length && !extent(*length, axis_len))
    return false;
  if (counts)
    return typed_indices(*counts) &&
           (counts->ndim() == 0 || (counts->ndim() == 1 && (counts->size(0) == 1 || counts->size(0) == n)));
  return repeat >= 0 && multiply(n, repeat) && axis_len == n;
}
inline bool segments(const Tensor &x, const Tensor &out, const Maybe &lengths, const Maybe &offsets,
                     const Maybe &indices, std::int64_t dim, const std::string &method) {
  if (!x.ndim() || !axis(x, dim) || indices || bool(lengths) == bool(offsets) ||
      (method != "sum" && method != "mean" && method != "prod" && method != "amax" && method != "amin" &&
       method != "min" && method != "max"))
    return false;
  auto d = normalize(x, dim);
  const auto &partition = lengths ? *lengths : *offsets;
  if (partition.ndim() != d + 1 || !partition.size(d) || !typed_indices(partition))
    return false;
  auto s = sizes(x);
  for (std::size_t i = 0; i < d; ++i)
    if (s[i] != partition.size(i))
      return false;
  s[d] = partition.size(d) - (offsets ? 1 : 0);
  return matches(out, s);
}
inline bool integer_index(const Tensor &x, const Tensors &indices, const Tensor &out) {
  if (indices.size() > x.ndim())
    return false;
  Sizes dims;
  for (const auto &i : indices)
    if (!typed_indices(i) || !merge(dims, sizes(i)))
      return false;
  for (auto i = indices.size(); i < x.ndim(); ++i)
    dims.push_back(x.size(i));
  return matches(out, dims);
}
inline bool take_along(const Tensor &x, const Tensor &i, const Tensor &y, Dim dim) {
  std::size_t n;
  if (!dim)
    return unary_detail::element_count(i, n) && exactly(y, {n});
  if (x.ndim() != i.ndim() || !x.ndim() || !axis(x, *dim))
    return false;
  auto s = sizes(x);
  s[normalize(x, *dim)] = 1;
  return merge(s, sizes(i)) && matches(y, s);
}
inline bool index_select(const Tensor &x, const Tensor &i, const Tensor &y, std::int64_t dim) {
  if (!typed_indices(i) || i.ndim() > 1 || !axis(x, dim))
    return false;
  auto count = i.ndim() ? i.size(0) : 1;
  if (!x.ndim())
    return !y.ndim() && count == 1;
  auto s = sizes(x);
  s[normalize(x, dim)] = count;
  return matches(y, s);
}
inline bool identity_labels(const Tensor &x, const Tensor &y, std::int64_t count) {
  if (y.ndim() != x.ndim() + 1 || !y.size(x.ndim()) || (count != -1 && !extent(count, y.size(x.ndim()))))
    return false;
  for (std::size_t i = 0; i < x.ndim(); ++i)
    if (x.size(i) != y.size(i))
      return false;
  return true;
}
inline bool coordinates(const Tensor &x, const Tensor &y, Dim count) {
  std::size_t capacity;
  return y.ndim() == 2 && y.size(1) == x.ndim() &&
         (count ? extent(*count, y.size(0))
                : unary_detail::element_count(x, capacity) && y.size(0) <= capacity);
}
} // namespace infini::ops::rules::functional_metadata
