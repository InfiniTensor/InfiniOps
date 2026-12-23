#pragma once
#include <infini/ops/rules/multi_view_v1.h>
#include <cmath>
#include <initializer_list>
#include <limits>

namespace infini::ops::rules::row_views {
using multi_view_detail::Views;
using multi_view_detail::validate;

inline bool dense(Views group) {
  for (const auto *t : group)
    if (t && !t->IsContiguous()) return false;
  return true;
}

inline bool same_dtype(DataType dtype, Views group) {
  for (const auto *t : group)
    if (t->dtype() != dtype) return false;
  return true;
}

inline bool rows(const Tensor &t, size_t count, size_t width) {
  return width && t.ndim() && t.size(-1) == width && t.numel() / width == count;
}

// Pitched kernels advance by one constant pitch across all leading axes.
inline bool pitched(const Tensor &t) {
  if (!t.ndim() || t.stride(-1) != 1) return false;
  if (t.ndim() == 1 || !t.numel()) return true;
  size_t stride = t.stride(-2);
  for (size_t d = t.ndim() - 1; d-- > 0;) {
    if (t.size(d) > 1 && size_t(t.stride(d)) != stride) return false;
    if (d && stride > SIZE_MAX / t.size(d)) return false;
    if (d) stride *= t.size(d);
  }
  return true;
}

inline bool indices(const Tensor &t, size_t count) {
  return t.ndim() == 1 && t.numel() == count &&
         (t.dtype() == DataType::kInt32 || t.dtype() == DataType::kInt64);
}
} // namespace infini::ops::rules::row_views
