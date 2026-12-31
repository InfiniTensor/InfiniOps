#pragma once
#include <infini/ops/rules/functional_geometry.h>

namespace infini::ops::rules::functional_metadata {
inline Sizes promote(Sizes s, std::size_t rank) {
  if (s.empty())
    s.resize(rank, 1);
  if (rank >= 2 && s.size() == 1)
    s.insert(s.begin(), 1);
  if (rank == 3 && s.size() == 2)
    s.push_back(1);
  return s;
}
inline bool at_least(const Tensor &x, const Tensor &y, std::size_t n) {
  return matches(y, promote(sizes(x), n));
}
inline bool at_least(const Tensors &x, const Tensors &y, std::size_t n) {
  if (x.size() != y.size())
    return false;
  for (std::size_t i = 0; i < x.size(); ++i)
    if (!at_least(x[i], y[i], n))
      return false;
  return true;
}
inline bool parallel(const Tensors &x, const Tensors &y, bool broadcasted) {
  if (x.size() != y.size())
    return false;
  Sizes s;
  if (broadcasted)
    for (auto &v : x)
      if (!merge(s, sizes(v)))
        return false;
  for (std::size_t i = 0; i < x.size(); ++i)
    if (broadcasted ? !matches(y[i], s) : x[i].shape() != y[i].shape())
      return false;
  return true;
}
inline bool tile(const Tensor &x, const Tensor &y, const Axes &dims, bool expand, bool pad) {
  if ((!pad && dims.size() < x.ndim()) || y.ndim() != std::max(x.ndim(), dims.size()))
    return false;
  for (std::size_t i = 1; i <= y.ndim(); ++i) {
    auto n = i > x.ndim() ? std::size_t(1) : x.size(x.ndim() - i);
    auto repeat = i > dims.size() ? 1 : dims[dims.size() - i];
    if (expand) {
      if (repeat == -1 && i <= x.ndim())
        repeat = n;
      if (repeat < 0 || (n != 1 && !extent(repeat, n)))
        return false;
      n = repeat;
    } else if (repeat < 0 || !multiply(n, repeat))
      return false;
    if (y.size(y.ndim() - i) != n)
      return false;
  }
  return true;
}
inline std::size_t clipped(std::int64_t i, std::size_t n) {
  if (i >= 0)
    return std::min<std::size_t>(i, n);
  return in_range(i, n) ? wrap(i, n) : 0;
}
enum class Partition { Unbind, Split, Chunk, Sections, Indices, Sizes };
inline std::size_t ceil_div(std::size_t n, std::size_t q) { return n / q + (n % q != 0); }
inline bool parts(const Tensor &x, const Tensors &ys, std::int64_t dim, Partition mode, std::int64_t arg) {
  if (!x.ndim() || !axis(x, dim))
    return false;
  auto s = sizes(x);
  auto d = normalize(x, dim);
  auto n = s[d];
  if (mode == Partition::Unbind) {
    s.erase(s.begin() + d);
    return n == ys.size() &&
           std::all_of(ys.begin(), ys.end(), [&](const Tensor &y) { return matches(y, s); });
  }
  if (arg <= 0 || !n)
    return false;
  std::size_t width = mode == Partition::Chunk ? ceil_div(n, arg) : arg;
  bool even = mode == Partition::Sections;
  if (ys.size() != (even ? static_cast<std::size_t>(arg) : ceil_div(n, width)))
    return false;
  for (std::size_t i = 0; i < ys.size(); ++i) {
    s[d] = even ? n / arg + (i < n % arg) : std::min(n - width * i, width);
    if (!matches(ys[i], s))
      return false;
  }
  return true;
}
inline bool parts(const Tensor &x, const Tensors &ys, std::int64_t dim, Partition mode, const Axes &args) {
  bool indices = mode == Partition::Indices;
  if (!x.ndim() || !axis(x, dim) || ys.size() != args.size() + indices)
    return false;
  auto s = sizes(x);
  auto d = normalize(x, dim);
  auto n = s[d];
  std::size_t offset = 0;
  for (std::size_t i = 0; i < ys.size(); ++i) {
    if (indices) {
      auto end = i == args.size() ? n : clipped(args[i], n);
      s[d] = end > offset ? end - offset : 0;
      offset = end;
    } else {
      if (args[i] < 0 || !add(offset, args[i]))
        return false;
      s[d] = args[i];
    }
    if (!matches(ys[i], s))
      return false;
  }
  return offset == n;
}
inline bool narrow(const Tensor &x, const Tensor &y, std::int64_t dim, Dim start, std::int64_t len) {
  if (!x.ndim() || !axis(x, dim) || len < 0)
    return false;
  auto s = sizes(x);
  auto &n = s[normalize(x, dim)];
  if (std::size_t(len) > n || (start && (!in_range(*start, n) || wrap(*start, n) > n - len)))
    return false;
  n = len;
  return matches(y, s);
}
inline bool slice(const Tensor &x, const Tensor &y, std::int64_t dim, Dim start, Dim end,
                  std::int64_t step) {
  if (!x.ndim() || !axis(x, dim) || step <= 0)
    return false;
  auto s = sizes(x);
  auto &n = s[normalize(x, dim)];
  auto first = clipped(start.value_or(0), n), last = end ? clipped(*end, n) : n;
  n = last > first ? ceil_div(last - first, step) : 0;
  return matches(y, s);
}
inline bool select_extent(const Tensor &x, const Tensor &y, std::int64_t dim, std::int64_t index) {
  if (!x.ndim() || !axis(x, dim))
    return false;
  auto s = sizes(x);
  auto d = normalize(x, dim);
  if (!in_range(index, s[d]))
    return false;
  s.erase(s.begin() + d);
  return matches(y, s);
}
inline bool unfold(const Tensor &x, const Tensor &y, std::int64_t dim, std::int64_t width,
                   std::int64_t step) {
  if (!axis(x, dim) || width < 0 || step <= 0)
    return false;
  if (!x.ndim())
    return width == 1 && exactly(y, {1});
  auto s = sizes(x);
  auto &n = s[normalize(x, dim)];
  if (std::size_t(width) > n)
    return false;
  n = (n - width) / step + 1;
  s.push_back(width);
  return matches(y, s);
}
inline bool diagonal(const Tensor &x, const Tensor &y, std::int64_t offset, std::int64_t a, std::int64_t b,
                     bool flat, bool embed, bool simple) {
  auto s = sizes(x);
  const std::size_t shift = offset < 0 ? 0 - std::size_t(offset) : std::size_t(offset);
  if (flat) {
    std::size_t count;
    return unary_detail::element_count(x, count) && add(count, shift) && exactly(y, {count, count});
  }
  if (simple && s.size() != 1 && s.size() != 2)
    return false;
  embed |= simple && s.size() == 1;
  Sizes dims;
  if (!positions(s.size() + embed, {a, b}, dims) || s.empty())
    return false;
  if (embed) {
    auto n = s.back();
    s.pop_back();
    if (!add(n, shift))
      return false;
    s.insert(s.begin() + std::min(dims[0], dims[1]), n);
    s.insert(s.begin() + std::max(dims[0], dims[1]), n);
  } else {
    auto rows = s[dims[0]], cols = s[dims[1]];
    auto &side = offset > 0 ? cols : rows;
    side = side >= shift ? side - shift : 0;
    s.erase(s.begin() + std::max(dims[0], dims[1]));
    s.erase(s.begin() + std::min(dims[0], dims[1]));
    s.push_back(std::min(rows, cols));
  }
  return matches(y, s);
}
inline bool reverse(const Tensor &x, const Tensor &y, bool matrix) {
  auto s = sizes(x);
  if (matrix && s.size() < 2)
    return false;
  std::reverse(matrix ? s.end() - 2 : s.begin(), s.end());
  return matches(y, s);
}
inline bool move_dims(const Tensor &x, const Tensor &y, const Axes &src, const Axes &dst) {
  Sizes a, b, s(x.ndim());
  if (src.size() != dst.size() || !positions(x.ndim(), src, a) || !positions(x.ndim(), dst, b))
    return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    s[b[i]] = x.size(a[i]);
  for (std::size_t i = 0, j = 0; i < s.size(); ++i) {
    if (std::find(b.begin(), b.end(), i) != b.end())
      continue;
    while (std::find(a.begin(), a.end(), j) != a.end())
      ++j;
    s[i] = x.size(j++);
  }
  return matches(y, s);
}
inline bool pixel(const Tensor &x, const Tensor &y, std::int64_t scale, bool up) {
  if (x.ndim() < 3 || scale <= 0)
    return false;
  auto s = sizes(x);
  for (std::size_t i = 1; i <= 2; ++i) {
    auto &large = s[s.size() - (up ? 3 : i)], &small = s[s.size() - (up ? i : 3)];
    if (large % scale || !multiply(small, scale))
      return false;
    large /= scale;
  }
  return matches(y, s);
}
inline bool meshgrid(const Tensors &x, const Tensors &y, const std::string &mode) {
  if (x.size() != y.size() || (mode != "ij" && mode != "xy"))
    return false;
  Sizes s;
  for (auto &v : x) {
    if (v.ndim() > 1)
      return false;
    s.push_back(v.ndim() ? v.size(0) : 1);
  }
  if (s.size() > 1 && mode == "xy")
    std::swap(s[0], s[1]);
  return std::all_of(y.begin(), y.end(), [&](const Tensor &t) { return matches(t, s); });
}
inline bool pad_list(const Tensors &x, const Tensor &y, bool batch_first) {
  if (x.empty() || !x.front().ndim())
    return false;
  auto s = sizes(x.front());
  for (auto &v : x) {
    if (v.ndim() != s.size() || !std::equal(s.begin() + 1, s.end(), v.shape().begin() + 1))
      return false;
    s[0] = std::max(s[0], v.size(0));
  }
  s.insert(s.begin() + !batch_first, x.size());
  return matches(y, s);
}
inline bool chunk_cat(const Tensors &xs, const Tensor &y, std::int64_t dim, std::int64_t chunks) {
  if (chunks <= 0 || xs.empty() || !axis(xs[0], dim))
    return false;
  auto d = normalize(xs[0], dim);
  auto s = sizes(xs[0]);
  s.resize(d);
  std::size_t width = 0;
  for (auto &x : xs) {
    if (x.ndim() <= d || !std::equal(s.begin(), s.end(), x.shape().begin()))
      return false;
    auto w = ceil_div(x.size(d), chunks);
    for (std::size_t i = d + 1; i < x.ndim(); ++i)
      if (!multiply(w, x.size(i)))
        return false;
    if (!add(width, w))
      return false;
  }
  s.push_back(chunks);
  s.push_back(width);
  return matches(y, s);
}
enum class Join { vstack, hstack, dstack, column_stack, block_diag, cartesian_prod, flatten_dense_tensors };
inline bool joined(const Tensors &xs, const Tensor &y, Join kind) {
  if (xs.empty())
    return false;
  if (kind == Join::flatten_dense_tensors || kind == Join::cartesian_prod) {
    bool product = kind == Join::cartesian_prod;
    std::size_t n = product;
    for (auto &x : xs) {
      std::size_t count;
      if (!unary_detail::element_count(x, count) ||
          !(product ? x.ndim() == 1 && multiply(n, count) : add(n, count)))
        return false;
    }
    return product && xs.size() > 1 ? exactly(y, {n, xs.size()}) : exactly(y, {n});
  }
  const auto rank = kind == Join::hstack ? 1 : kind == Join::dstack ? 3 : 2;
  std::size_t d = kind == Join::dstack
                      ? 2
                      : kind == Join::column_stack || (kind == Join::hstack && xs.front().ndim() > 1);
  Sizes dims;
  for (auto &x : xs) {
    auto s = promote(sizes(x), rank);
    if (kind == Join::column_stack && x.ndim() == 1)
      std::swap(s[0], s[1]);
    if (kind == Join::block_diag && s.size() != 2)
      return false;
    if (dims.empty())
      dims = s;
    else if (kind == Join::block_diag) {
      if (!add(dims[0], s[0]) || !add(dims[1], s[1]))
        return false;
    } else {
      if (s.size() != dims.size() || d >= s.size())
        return false;
      auto width = s[d];
      s[d] = dims[d];
      if (dims != s || !add(dims[d], width))
        return false;
    }
  }
  return matches(y, dims);
}
inline bool combinations(const Tensor &x, const Tensor &y, std::int64_t count, bool replace) {
  if (x.ndim() != 1 || count <= 0 || y.ndim() != 2 || !extent(count, y.size(1)))
    return false;
  auto n = x.size(0);
  if (replace && !add(n, count - 1))
    return false;
  if (n < std::size_t(count))
    return !y.size(0);
  std::size_t value = 1;
  for (std::size_t i = 1; i <= std::min<std::size_t>(count, n - count); ++i) {
    const auto divisor = std::gcd(value, i);
    value /= divisor;
    if (!multiply(value, (n + 1 - i) / (i / divisor)))
      return false;
  }
  return y.size(0) == value;
}
} // namespace infini::ops::rules::functional_metadata
