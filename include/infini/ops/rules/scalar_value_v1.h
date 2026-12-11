#pragma once
#include <infini/ops/runtime.h>

#include <cmath>

namespace infini::ops::rules::scalar_detail {
inline bool floating_storage(DataType dtype) {
  return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ||
         dtype == DataType::kFloat32 || dtype == DataType::kFloat64;
}

inline bool scalar_in_domain(const Tensor &out, double value) {
  bool signed_integer = false;
  switch (out.dtype()) {
  case DataType::kFloat16:
  case DataType::kBFloat16:
  case DataType::kFloat32:
  case DataType::kFloat64:
    return true;
  case DataType::kInt8:
  case DataType::kInt16:
  case DataType::kInt32:
  case DataType::kInt64:
    signed_integer = true;
    break;
  case DataType::kUInt8:
  case DataType::kUInt16:
  case DataType::kUInt32:
  case DataType::kUInt64:
    break;
  default:
    return false;
  }
  if (!std::isfinite(value))
    return false;
  const auto limit = std::ldexp(1.0, static_cast<int>(out.element_size() * 8) - signed_integer);
  const auto truncated = std::trunc(value);
  return truncated >= (signed_integer ? -limit : 0.0) && truncated < limit;
}
} // namespace infini::ops::rules::scalar_detail
