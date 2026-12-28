#pragma once
#include <infini/ops/detail/dtype.h>
#include <infini/ops/rules/functional_metadata.h>
#include <infini/ops/rules/unary_pointwise_v1.h>
#include <numeric>
#include <string>

namespace infini::ops::rules::functional_metadata {
using Sizes = std::vector<std::size_t>;
using Axes = std::vector<std::int64_t>;
using Tensors = std::vector<Tensor>;
using Maybe = std::optional<Tensor>;
using Dim = std::optional<std::int64_t>;

inline Sizes sizes(const Tensor &x) {
  const auto v = x.shape();
  return Sizes(v.begin(), v.end());
}
inline bool matches(const Tensor &y, const Sizes &shape) {
  return y.ndim() == shape.size() && std::equal(shape.begin(), shape.end(), y.shape().begin());
}
inline bool exactly(const Tensor &y, std::initializer_list<std::size_t> shape) {
  return y.ndim() == shape.size() && std::equal(shape.begin(), shape.end(), y.shape().begin());
}
inline bool extent(std::int64_t size, std::size_t value) {
  return size >= 0 && static_cast<std::size_t>(size) == value;
}
inline bool multiply(std::size_t &value, std::size_t factor) {
  if (factor && value > unary_detail::max_span / factor)
    return false;
  value *= factor;
  return true;
}
inline bool add(std::size_t &value, std::size_t offset) {
  return value <= unary_detail::max_span && unary_detail::extend_span(value, offset, 1);
}
inline bool merge(Sizes &s, const Sizes &other) {
  if (other.size() > s.size())
    s.insert(s.begin(), other.size() - s.size(), 1);
  auto it = s.end() - other.size();
  for (auto n : other) {
    if (*it != 1 && n != 1 && n != *it)
      return false;
    if (*it == 1)
      *it = n;
    ++it;
  }
  return true;
}
inline bool expandable(const Tensor &x, const Tensor &out) {
  if (x.ndim() > out.ndim())
    return false;
  for (std::size_t i = 1; i <= x.ndim(); ++i)
    if (x.size(x.ndim() - i) != 1 && x.size(x.ndim() - i) != out.size(out.ndim() - i))
      return false;
  return true;
}
inline bool scaled_axis(const Tensor &x, const Tensor &out, std::int64_t dim, std::size_t numerator,
                        std::size_t denominator) {
  if (!denominator || !x.ndim() || !axis(x, dim))
    return false;
  auto s = sizes(x);
  auto &n = s[normalize(x, dim)];
  if (!multiply(n, numerator) || n % denominator)
    return false;
  n /= denominator;
  return matches(out, s);
}
inline bool named_dtype(DataType dtype, const std::string &key) {
  if (key == "bool")
    return detail::is_boolean_dtype(dtype);
  if (key == "float32")
    return dtype == DataType::kFloat32;
  if (key == "float16")
    return dtype == DataType::kFloat16;
  if (key == "bfloat16")
    return dtype == DataType::kBFloat16;
  if (key == "float64")
    return dtype == DataType::kFloat64;
  if (key == "uint8")
    return dtype == DataType::kUInt8;
  if (key == "int8")
    return dtype == DataType::kInt8;
  if (key == "int16")
    return dtype == DataType::kInt16;
  if (key == "int32")
    return dtype == DataType::kInt32;
  return key == "int64" && dtype == DataType::kInt64;
}
inline bool selected_dtype(const Tensor &out, const std::optional<std::string> &key, DataType fallback) {
  return key ? named_dtype(out.dtype(), *key) : out.dtype() == fallback;
}
inline bool corresponding(const Tensors &in, const Tensors &out) {
  if (in.size() != out.size())
    return false;
  for (std::size_t i = 0; i < in.size(); ++i)
    if (in[i].dtype() != out[i].dtype())
      return false;
  return true;
}
inline bool all_of_type(const Tensors &ts, DataType dt) {
  return std::all_of(ts.begin(), ts.end(), [dt](const Tensor &t) { return t.dtype() == dt; });
}
inline bool in_range(std::int64_t v, std::size_t length) {
  return length <= unary_detail::max_span && v >= -static_cast<std::int64_t>(length) &&
         v < static_cast<std::int64_t>(length);
}
inline std::size_t wrap(std::int64_t value, std::size_t length) {
  return value < 0 ? length + value : static_cast<std::size_t>(value);
}
inline bool positions(std::size_t rank, const Axes &dims, Sizes &normalized) {
  for (auto d : dims) {
    if (!in_range(d, rank))
      return false;
    auto i = wrap(d, rank);
    if (std::find(normalized.begin(), normalized.end(), i) != normalized.end())
      return false;
    normalized.push_back(i);
  }
  return true;
}
inline bool typed_indices(const Tensor &x) {
  return x.dtype() == DataType::kInt32 || x.dtype() == DataType::kInt64;
}
} // namespace infini::ops::rules::functional_metadata
