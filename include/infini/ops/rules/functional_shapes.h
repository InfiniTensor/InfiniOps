#pragma once

#include <infini/ops/rules/functional_metadata.h>

namespace infini::ops::rules::functional_metadata {

inline bool spatial(const Tensor &x, const Tensor &out, const std::vector<std::int64_t> &size) {
  if (x.ndim() != out.ndim() || size.size() >= x.ndim()) return false;
  const auto prefix = x.ndim() - size.size();
  for (std::size_t i = 0; i < prefix; ++i)
    if (x.size(i) != out.size(i)) return false;
  for (std::size_t i = 0; i < size.size(); ++i)
    if (size[i] < 0 || static_cast<std::uint64_t>(size[i]) != out.size(i + prefix)) return false;
  return true;
}

inline bool linear(const Tensor &x, const Tensor &weight, const Tensor &out) {
  if (x.ndim() == 0 || (weight.ndim() != 1 && weight.ndim() != 2) ||
      x.size(x.ndim() - 1) != weight.size(weight.ndim() - 1) ||
      out.ndim() != x.ndim() - 1 + (weight.ndim() - 1)) return false;
  for (std::size_t i = 0; i + 1 < x.ndim(); ++i)
    if (x.size(i) != out.size(i)) return false;
  return weight.ndim() == 1 || out.size(out.ndim() - 1) == weight.size(0);
}

inline bool stack(const std::vector<Tensor> &xs, const Tensor &out, std::int64_t dim) {
  if (xs.empty() || !axis(out, dim) || out.ndim() != xs[0].ndim() + 1) return false;
  const auto d = normalize(out, dim);
  if (out.size(d) != xs.size()) return false;
  for (const auto &x : xs)
    if (x.shape() != xs[0].shape()) return false;
  for (std::size_t i = 0; i < xs[0].ndim(); ++i)
    if (xs[0].size(i) != out.size(i >= d ? i + 1 : i)) return false;
  return true;
}

inline bool square_matrix(const Tensor &x) {
  return x.ndim() >= 2 && x.size(x.ndim() - 1) == x.size(x.ndim() - 2);
}

inline bool batch_prefix(const Tensor &x, const Tensor &out, std::size_t skip) {
  if (x.ndim() != out.ndim() + skip) return false;
  for (std::size_t i = 0; i < out.ndim(); ++i)
    if (x.size(i) != out.size(i)) return false;
  return true;
}

} // namespace infini::ops::rules::functional_metadata
