#pragma once
#include <infini/ops/rules/functional_geometry.h>

namespace infini::ops::rules::functional_metadata {
inline bool pair_result(const Tensor &x, const Tensor &y, const Tensor &out) {
  auto s = sizes(x);
  if (x.dtype() != y.dtype() || !merge(s, sizes(y)))
    return false;
  s.push_back(2);
  return matches(out, s);
}
inline std::optional<Axes> fft_length(Dim n) {
  if (n)
    return Axes{*n};
  return std::nullopt;
}
inline bool spectrum(const Tensor &x, const Tensor &out, const std::optional<Axes> &dim,
                     const std::optional<Axes> &lengths, bool pairs_in, bool pairs_out, bool half,
                     bool expand, Dim last) {
  auto s = sizes(x);
  if (pairs_in) {
    if (s.empty() || s.back() != 2)
      return false;
    s.pop_back();
  }
  Sizes axes;
  if (dim) {
    if (!positions(s.size(), *dim, axes))
      return false;
  } else {
    const auto n = lengths ? lengths->size() : s.size();
    if (n > s.size())
      return false;
    axes.resize(n);
    std::iota(axes.begin(), axes.end(), s.size() - n);
  }
  if (axes.empty() || (lengths && lengths->size() != axes.size()))
    return false;
  for (std::size_t i = 0; i < axes.size(); ++i) {
    auto n = lengths ? (*lengths)[i] : -1;
    auto &size = s[axes[i]];
    if (n > 0)
      size = n;
    else if (n != -1)
      return false;
    else if (expand && i + 1 == axes.size()) {
      if (size <= 1)
        return false;
      --size;
      if (!multiply(size, 2))
        return false;
    }
  }
  if (half)
    s[axes.back()] = s[axes.back()] / 2 + 1;
  if (last) {
    if (*last <= 0)
      return false;
    s[axes.back()] = *last;
  }
  if (pairs_out)
    s.push_back(2);
  return matches(out, s);
}
inline bool frames(const Tensor &x, const Tensor &y, std::int64_t n, Dim hop, Dim win, bool center,
                   std::optional<bool> half, std::optional<bool> aligned) {
  if (n <= 0 || !x.ndim() || x.ndim() > 2)
    return false;
  auto stride = hop.value_or(n / 4), width = win.value_or(n);
  if (stride <= 0 || width <= 0 || width > n)
    return false;
  auto s = sizes(x);
  auto length = s.back();
  auto span = std::size_t(aligned.value_or(false) ? width : n);
  if ((center && !add(length, 2 * (n / 2))) || length < span)
    return false;
  s.back() = half.value_or(true) ? n / 2 + 1 : n;
  s.push_back(1 + (length - span) / stride);
  s.push_back(2);
  return matches(y, s);
}
} // namespace infini::ops::rules::functional_metadata
