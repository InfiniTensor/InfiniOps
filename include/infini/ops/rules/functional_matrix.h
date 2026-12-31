#pragma once
#include <infini/ops/rules/functional_geometry.h>

namespace infini::ops::rules::functional_metadata {
inline std::size_t minor_dimension(const Tensor &x) {
  return std::min(x.size(x.ndim() - 1), x.size(x.ndim() - 2));
}
inline bool matrix_result(const Tensor &x, const Tensor &y, std::initializer_list<std::size_t> tail) {
  if (x.ndim() < 2 || x.ndim() - 2 + tail.size() != y.ndim())
    return false;
  for (std::size_t i = 0; i < x.ndim() - 2; ++i)
    if (x.size(i) != y.size(i))
      return false;
  auto i = x.ndim() - 2;
  for (auto d : tail)
    if (y.size(i++) != d)
      return false;
  return true;
}
inline bool decomposition(const Tensor &x, const Tensor &q, const Tensor &r, const std::string &mode) {
  if (x.ndim() < 2 || (mode != "reduced" && mode != "r" && mode != "complete"))
    return false;
  auto m = x.size(x.ndim() - 2), n = x.size(x.ndim() - 1), k = mode == "complete" ? m : minor_dimension(x);
  return (mode == "r" ? exactly(q, {0}) : matrix_result(x, q, {m, k})) && matrix_result(x, r, {k, n});
}
inline bool decomposition(const Tensor &x, const Tensor &u, const Tensor &s, const Tensor &vh, bool full) {
  if (x.ndim() < 2)
    return false;
  auto m = x.size(x.ndim() - 2), n = x.size(x.ndim() - 1), k = minor_dimension(x);
  return matrix_result(x, u, {m, full ? m : k}) && matrix_result(x, s, {k}) &&
         matrix_result(x, vh, {full ? n : k, n});
}
inline bool matrix_tolerance(const Tensor &x, const Tensor &out, const Maybe &atol, const Maybe &rtol,
                             bool pinv) {
  if (x.ndim() < 2)
    return false;
  auto s = sizes(x);
  s.resize(s.size() - 2);
  if ((atol && !merge(s, sizes(*atol))) || (rtol && !merge(s, sizes(*rtol))))
    return false;
  if (pinv) {
    s.push_back(x.size(x.ndim() - 1));
    s.push_back(x.size(x.ndim() - 2));
  }
  return matches(out, s);
}
inline bool solve(const Tensor &x, const Tensor &b, const Tensor &out, bool left,
                  bool vector_rhs) {
  if (x.ndim() < 2 || !b.ndim())
    return false;
  auto s = sizes(x), t = sizes(b);
  auto n = s.back();
  s.pop_back();
  if (s.back() != n)
    return false;
  // Only solve/solve_ex accept an unbatched or batch-matched vector.
  if (!vector_rhs && t.size() == 1)
    return false;
  bool vector = vector_rhs && (t.size() == 1 || t == s);
  s.pop_back();
  auto k = t.back();
  t.pop_back();
  if (vector) {
    if (!left || k != n || !merge(s, t))
      return false;
  } else {
    auto m = t.back();
    t.pop_back();
    if ((left ? m : k) != n || !merge(s, t))
      return false;
    s.push_back(m);
  }
  s.push_back(k);
  return matches(out, s);
}
inline bool least_squares(const Tensor &x, const Tensor &b, const Tensor &solution, const Tensor &residual,
                          const Tensor &rank, const Tensor &singular,
                          const std::optional<std::string> &driver) {
  if (x.ndim() < 2 || !b.ndim() || b.ndim() + 1 < x.ndim() || b.ndim() > x.ndim())
    return false;
  bool vector = b.ndim() < x.ndim();
  auto s = sizes(x), t = sizes(b);
  auto n = s.back();
  s.pop_back();
  auto m = s.back();
  s.pop_back();
  auto columns = t.back();
  if (!vector)
    t.pop_back();
  if (t.back() != m)
    return false;
  t.pop_back();
  if (!merge(s, t))
    return false;
  auto r = s;
  s.push_back(n);
  if (!vector)
    s.push_back(columns);
  r.push_back(vector ? 1 : columns);
  if (!matches(solution, s))
    return false;
  bool gels = driver && *driver == "gels", pivot = driver && *driver == "gelsy";
  bool svd = driver && (*driver == "gelsd" || *driver == "gelss");
  if (driver && !gels && !pivot && !svd)
    return false;
  return ((exactly(residual, {0}) && (!gels || m <= n)) || (!pivot && m > n && matches(residual, r))) &&
         ((!gels && matrix_result(x, rank, {})) || (!pivot && !svd && exactly(rank, {0}))) &&
         ((!svd && exactly(singular, {0})) ||
          ((svd || !driver) && matrix_result(x, singular, {std::min(m, n)})));
}
inline bool multi_dot(const Tensors &ts, const Tensor &out) {
  if (ts.size() < 2)
    return false;
  Sizes s;
  for (std::size_t i = 0; i < ts.size(); ++i) {
    auto &x = ts[i];
    if (x.ndim() != 2 && !((!i || i + 1 == ts.size()) && x.ndim() == 1))
      return false;
    if (i && ts[i - 1].size(ts[i - 1].ndim() - 1) != x.size(0))
      return false;
  }
  if (ts.front().ndim() == 2)
    s.push_back(ts.front().size(0));
  if (ts.back().ndim() == 2)
    s.push_back(ts.back().size(1));
  return matches(out, s);
}
inline bool vecdot(const Tensor &x, const Tensor &y, const Tensor &out, std::int64_t dim) {
  auto s = sizes(x);
  if (!merge(s, sizes(y)) || !in_range(dim, s.size()))
    return false;
  s.erase(s.begin() + wrap(dim, s.size()));
  return matches(out, s);
}
inline bool vander(const Tensor &x, const Tensor &y, Dim n) {
  if (!x.ndim() || (n && *n < 0))
    return false;
  auto s = sizes(x);
  s.push_back(n ? static_cast<std::size_t>(*n) : s.back());
  return matches(y, s);
}
inline bool tensor_inverse(const Tensor &x, const Tensor &y, std::int64_t ind) {
  if (ind <= 0 || std::size_t(ind) > x.ndim())
    return false;
  auto s = sizes(x);
  std::size_t a = 1, b = 1;
  for (std::size_t i = 0; i < s.size(); ++i)
    if (!multiply(i < std::size_t(ind) ? a : b, s[i]))
      return false;
  std::rotate(s.begin(), s.begin() + ind, s.end());
  return a == b && matches(y, s);
}
inline bool tensor_solve(const Tensor &x, const Tensor &b, const Tensor &y,
                         const std::optional<Axes> &dims) {
  Sizes axes, s;
  if (b.ndim() > x.ndim() || (dims && !positions(x.ndim(), *dims, axes)))
    return false;
  for (std::size_t i = 0; i < x.ndim(); ++i)
    if (std::find(axes.begin(), axes.end(), i) == axes.end())
      s.push_back(x.size(i));
  for (auto i : axes)
    s.push_back(x.size(i));
  s.erase(s.begin(), s.begin() + b.ndim());
  return matches(y, s);
}
} // namespace infini::ops::rules::functional_metadata
