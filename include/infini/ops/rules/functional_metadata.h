#pragma once

#include <infini/ops/runtime.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

// Metadata only. Never run the dispatcher, dereference caller data, allocate a
// device tensor or ask a stream to finish while answering a support query.
namespace infini::ops::rules::functional_metadata {

inline bool floating(const Tensor &t) {
  const auto d = t.dtype();
  return d == DataType::kFloat16 || d == DataType::kBFloat16 ||
         d == DataType::kFloat32 || d == DataType::kFloat64;
}

inline bool same(const Tensor &x, const Tensor &out) {
  return out.dtype() == x.dtype() && out.shape() == x.shape();
}

// Scalars admit both 0 and -1 but do not acquire a new dimension.
inline bool axis(const Tensor &x, std::int64_t dim) {
  const auto n = x.ndim() ? static_cast<std::int64_t>(x.ndim()) : 1;
  return dim >= -n && dim < n;
}

inline std::size_t normalize(const Tensor &x, std::int64_t dim) {
  if (!x.ndim()) return 0;
  return dim < 0 ? static_cast<std::size_t>(static_cast<std::int64_t>(x.ndim()) + dim)
                 : static_cast<std::size_t>(dim);
}

inline bool reduce(const Tensor &x, const Tensor &out,
                   std::optional<std::int64_t> dim, bool keep) {
  if (dim && !axis(x, *dim)) return false;
  std::size_t j = 0;
  for (std::size_t i = 0; i < x.ndim(); ++i) {
    const bool selected = !dim || normalize(x, *dim) == i;
    if (selected && !keep) continue;
    if (j >= out.ndim() || out.size(j++) != (selected ? 1 : x.size(i))) return false;
  }
  return j == out.ndim();
}

inline bool reduce(const Tensor &x, const Tensor &out,
                   const std::vector<std::int64_t> &dims, bool keep) {
  if (dims.size() > (x.ndim() ? x.ndim() : 1)) return false;
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (!axis(x, dims[i])) return false;
    for (std::size_t j = 0; j < i; ++j)
      if (normalize(x, dims[i]) == normalize(x, dims[j])) return false;
  }
  std::size_t j = 0;
  for (std::size_t i = 0; i < x.ndim(); ++i) {
    const bool selected = dims.empty() || std::any_of(dims.begin(), dims.end(),
        [&](auto d) { return normalize(x, d) == i; });
    if (selected && !keep) continue;
    if (j >= out.ndim() || out.size(j++) != (selected ? 1 : x.size(i))) return false;
  }
  return j == out.ndim();
}

inline bool reduce(const Tensor &x, const Tensor &out,
                   const std::optional<std::vector<std::int64_t>> &dims, bool keep) {
  return dims ? reduce(x, out, *dims, keep)
              : reduce(x, out, std::optional<std::int64_t>{}, keep);
}

inline bool select_k(const Tensor &x, const Tensor &out, std::int64_t dim,
                     std::int64_t k, bool top, bool keep) {
  if (!axis(x, dim) || k < (top ? 0 : 1)) return false;
  const auto d = normalize(x, dim);
  const auto count = static_cast<std::uint64_t>(k);
  if (count > (x.ndim() ? x.size(d) : 1)) return false;
  if (!top) return reduce(x, out, dim, keep);
  if (out.ndim() != x.ndim()) return false;
  for (std::size_t i = 0; i < x.ndim(); ++i)
    if (out.size(i) != (i == d ? count : x.size(i))) return false;
  return true;
}

inline bool broadcast(const Tensor &x, const Tensor &y, const Tensor &out) {
  const auto rank = std::max(x.ndim(), y.ndim());
  if (out.ndim() != rank) return false;
  for (std::size_t i = 1; i <= rank; ++i) {
    const auto l = i <= x.ndim() ? x.size(x.ndim() - i) : 1;
    const auto r = i <= y.ndim() ? y.size(y.ndim() - i) : 1;
    if ((l != 1 && r != 1 && l != r) || out.size(rank - i) != (l == 1 ? r : l))
      return false;
  }
  return true;
}

inline bool extents(const Tensor &out, const std::vector<std::int64_t> &sizes) {
  if (out.ndim() != sizes.size()) return false;
  for (std::size_t i = 0; i < sizes.size(); ++i)
    if (sizes[i] < 0 || static_cast<std::uint64_t>(sizes[i]) != out.size(i)) return false;
  return true;
}

// Same traversal as the generated tape. Each floating leaf contributes
// exactly one gradient of its own size and type, in schema and list order.
class Gradients {
  const std::vector<Tensor> &results_;
  std::size_t next_ = 0;

public:
  explicit Gradients(const std::vector<Tensor> &results) : results_(results) {}
  bool consume(const Tensor &x) {
    return !floating(x) || (next_ < results_.size() && same(x, results_[next_++]));
  }
  bool consume(const std::optional<Tensor> &x) { return !x || consume(*x); }
  bool consume(const std::vector<Tensor> &xs) {
    for (const auto &x : xs)
      if (!consume(x)) return false;
    return true;
  }
  bool complete(const std::vector<Tensor> &cotangents) const {
    return next_ && next_ == results_.size() && !cotangents.empty() &&
           std::all_of(cotangents.begin(), cotangents.end(), floating);
  }
};

} // namespace infini::ops::rules::functional_metadata
