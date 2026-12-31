#pragma once
#include <infini/ops/rules/functional_geometry.h>

#include <array>
#include <string_view>

namespace infini::ops::rules::functional_metadata {

// addmv, (b)mm and outer-product families have distinct rank requirements.
// Batched products require equal batch sizes even when the addend broadcasts.
inline bool matrix_product(const Tensor &a, const Tensor &b, const Tensor &out,
                           bool sum_batch, std::size_t left_rank, std::size_t right_rank) {
  if (a.ndim() != left_rank || b.ndim() != right_rank || a.dtype() != b.dtype()) return false;
  if (left_rank == 1 && right_rank == 1)
    return exactly(out, {a.size(0), b.size(0)});
  if (left_rank == 2 && (right_rank == 1 || right_rank == 2)) {
    if (a.size(1) != b.size(0)) return false;
    return right_rank == 1 ? exactly(out, {a.size(0)}) : exactly(out, {a.size(0), b.size(1)});
  }
  if (left_rank != 3 || right_rank != 3 || a.size(0) != b.size(0) || a.size(2) != b.size(1))
    return false;
  return sum_batch ? exactly(out, {a.size(1), b.size(2)})
                   : exactly(out, {a.size(0), a.size(1), b.size(2)});
}

inline bool bilinear(const Tensor &a, const Tensor &b, const Tensor &weight,
                     const Maybe &bias, const Tensor &out) {
  if (!a.ndim() || a.ndim() != b.ndim() || weight.ndim() != 3 ||
      a.dtype() != b.dtype() || a.dtype() != weight.dtype() ||
      (bias && (bias->dtype() != weight.dtype() || !exactly(*bias, {weight.size(0)})))) return false;
  auto shape = sizes(a);
  if (shape.back() != weight.size(1) || b.size(shape.size() - 1) != weight.size(2)) return false;
  for (std::size_t i = 0; i + 1 < shape.size(); ++i)
    if (shape[i] != b.size(i)) return false;
  shape.back() = weight.size(0);
  return matches(out, shape);
}

inline bool distances(const Tensor &x, const Tensor &y, const Tensor &out, bool backward = false) {
  if (x.ndim() < 2 || y.ndim() < 2 || x.dtype() != y.dtype() || x.dtype() != out.dtype() ||
      x.size(x.ndim() - 1) != y.size(y.ndim() - 1)) return false;
  auto a = sizes(x), b = sizes(y);
  a.resize(a.size() - 2);
  b.resize(b.size() - 2);
  if (!merge(a, b)) return false;
  a.push_back(x.size(x.ndim() - 2));
  // _cdist_backward returns the gradient before reducing broadcasted batches.
  a.push_back(backward ? x.size(x.ndim() - 1) : y.size(y.ndim() - 2));
  return matches(out, a);
}

inline bool pdist(const Tensor &x, const Tensor &out) {
  if (x.ndim() != 2 || x.dtype() != out.dtype()) return false;
  const auto n = x.size(0);
  if (n < 2) return exactly(out, {0});
  std::size_t count = n % 2 ? n : n / 2;
  return multiply(count, n % 2 ? (n - 1) / 2 : n - 1) && exactly(out, {count});
}

inline bool vector_reduction(const Tensor &x, const Tensor &y, const Tensor &out,
                             std::int64_t dim, bool keep) {
  auto shape = sizes(x);
  if (!merge(shape, sizes(y))) return false;
  if (shape.empty()) return (dim == 0 || dim == -1) && !out.ndim();
  if (!in_range(dim, shape.size())) return false;
  const auto d = wrap(dim, shape.size());
  if (keep) shape[d] = 1;
  else shape.erase(shape.begin() + d);
  return matches(out, shape);
}

inline bool linear_combination(const Tensor &x, const Tensor &coefficients, const Tensor &out) {
  if (!x.ndim() || coefficients.ndim() != 2 || x.dtype() != coefficients.dtype() ||
      coefficients.size(1) != x.size(0)) return false;
  auto shape = sizes(x);
  shape.front() = coefficients.size(0);
  return matches(out, shape);
}

inline bool kron(const Tensor &a, const Tensor &b, const Tensor &out) {
  const auto rank = std::max(a.ndim(), b.ndim());
  if (out.ndim() != rank) return false;
  for (std::size_t i = 1; i <= rank; ++i) {
    std::size_t size = i <= a.ndim() ? a.size(a.ndim() - i) : 1;
    if (i <= b.ndim() && !multiply(size, b.size(b.ndim() - i))) return false;
    if (size != out.size(rank - i)) return false;
  }
  return true;
}

inline bool inner(const Tensor &a, const Tensor &b, const Tensor &out) {
  if (!a.ndim() || !b.ndim()) return matches(out, sizes(a.ndim() ? a : b));
  if (a.size(a.ndim() - 1) != b.size(b.ndim() - 1) || a.dtype() != b.dtype()) return false;
  auto shape = sizes(a);
  shape.pop_back();
  for (std::size_t i = 0; i + 1 < b.ndim(); ++i) shape.push_back(b.size(i));
  return matches(out, shape);
}

inline bool contract_axes(const Tensor &a, const Tensor &b, const Tensor &out,
                          const Axes &lhs, const Axes &rhs) {
  Sizes left, right, shape;
  if (a.dtype() != b.dtype() || lhs.size() != rhs.size() ||
      !positions(a.ndim(), lhs, left) || !positions(b.ndim(), rhs, right)) return false;
  for (std::size_t i = 0; i < left.size(); ++i) {
    const auto l = a.size(left[i]), r = b.size(right[i]);
    if (l != r && l != 1 && r != 1) return false;
  }
  auto free_axes = [&](const Tensor &x, const Sizes &contracted) {
    for (std::size_t i = 0; i < x.ndim(); ++i)
      if (std::find(contracted.begin(), contracted.end(), i) == contracted.end())
        shape.push_back(x.size(i));
  };
  free_axes(a, left);
  free_axes(b, right);
  return matches(out, shape);
}

inline bool trilinear(const Tensor &a, const Tensor &b, const Tensor &c, const Tensor &out,
                      const Axes &ea, const Axes &eb, const Axes &ec,
                      const Axes &sum, std::int64_t unroll) {
  std::size_t rank = a.ndim();
  Sizes reduced, shape;
  if (!add(rank, ea.size()) || unroll < 0 || !in_range(unroll, rank) ||
      !positions(rank, sum, reduced)) return false;
  auto expand = [&](const Tensor &x, const Axes &dims) {
    Sizes inserted;
    if (x.dtype() != a.dtype() || x.ndim() > rank || rank - x.ndim() != dims.size() ||
        !positions(rank, dims, inserted)) return false;
    Sizes term(rank, 1);
    std::size_t source = 0;
    for (std::size_t d = 0; d < rank; ++d)
      if (std::find(inserted.begin(), inserted.end(), d) == inserted.end())
        term[d] = x.size(source++);
    return merge(shape, term);
  };
  if (!expand(a, ea) || !expand(b, eb) || !expand(c, ec)) return false;
  std::sort(reduced.rbegin(), reduced.rend());
  for (auto d : reduced) shape.erase(shape.begin() + d);
  return matches(out, shape);
}

namespace einsum_detail {
// ATen orders implicit output labels A..Z, a..z, preceded by the broadcast
// ellipsis. Repeated labels within an operand denote an exact diagonal.
constexpr std::size_t labels = 52;
struct Equation {
  std::array<std::size_t, labels> occurrences{}, extents{};
  Sizes ellipsis;

  static bool parse(std::string_view term, Sizes &axes) {
    bool dots = false;
    for (std::size_t i = 0; i < term.size(); ++i) {
      const char ch = term[i];
      if (ch == ' ') continue;
      if (ch >= 'A' && ch <= 'Z') axes.push_back(ch - 'A');
      else if (ch >= 'a' && ch <= 'z') axes.push_back(ch - 'a' + 26);
      else if (!dots && term.substr(i, 3) == "...") {
        axes.push_back(labels);
        i += 2;
        dots = true;
      } else return false;
    }
    return true;
  }

  bool operand(std::string_view term, const Tensor &x) {
    Sizes axes;
    if (!parse(term, axes)) return false;
    const auto named = axes.size() - std::count(axes.begin(), axes.end(), labels);
    if (named > x.ndim() || (named == axes.size() && named != x.ndim())) return false;
    std::array<std::optional<std::size_t>, labels> local{};
    std::size_t dim = 0;
    for (auto key : axes) {
      if (key == labels) {
        Sizes batch;
        for (std::size_t i = named; i < x.ndim(); ++i) batch.push_back(x.size(dim++));
        if (!merge(ellipsis, batch)) return false;
        continue;
      }
      const auto size = x.size(dim++);
      if (local[key] && *local[key] != size) return false;
      local[key] = size;
      if (!occurrences[key] || extents[key] == 1) extents[key] = size;
      else if (size != 1 && extents[key] != size) return false;
      ++occurrences[key];
    }
    return true;
  }

  bool result(std::string_view output, bool implicit, const Tensor &out) const {
    Sizes axes, shape;
    if (implicit) {
      axes.push_back(labels);
      for (std::size_t i = 0; i < labels; ++i)
        if (occurrences[i] == 1) axes.push_back(i);
    } else if (!parse(output, axes)) return false;
    std::array<bool, labels> seen{};
    for (auto key : axes) {
      if (key == labels) shape.insert(shape.end(), ellipsis.begin(), ellipsis.end());
      else {
        if (!occurrences[key] || seen[key]) return false;
        seen[key] = true;
        shape.push_back(extents[key]);
      }
    }
    return matches(out, shape);
  }
};

inline bool valid_path(const Axes &path, std::size_t count) {
  if (count == 1) return path.size() == 1 && path.front() == 0;
  if (path.size() % 2 || path.size() / 2 != count - 1) return false;
  for (std::size_t i = 0; i < path.size(); i += 2, --count) {
    const auto left = path[i], right = path[i + 1];
    if (left < 0 || right < 0 || left == right || !in_range(left, count) || !in_range(right, count))
      return false;
  }
  return true;
}
} // namespace einsum_detail

inline bool einsum(const Tensors &tensors, std::string_view equation,
                   const std::optional<Axes> &path, const Tensor &out) {
  if (tensors.empty() || !all_of_type(tensors, tensors.front().dtype()) ||
      (path && !einsum_detail::valid_path(*path, tensors.size()))) return false;
  einsum_detail::Equation parsed;
  const auto arrow = equation.find("->");
  auto terms = equation.substr(0, arrow);
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const auto comma = terms.find(',');
    if ((comma == std::string_view::npos) != (i + 1 == tensors.size()) ||
        !parsed.operand(terms.substr(0, comma), tensors[i])) return false;
    if (comma != std::string_view::npos) terms.remove_prefix(comma + 1);
  }
  const bool implicit = arrow == std::string_view::npos;
  return parsed.result(implicit ? std::string_view{} : equation.substr(arrow + 2), implicit, out);
}
} // namespace infini::ops::rules::functional_metadata
