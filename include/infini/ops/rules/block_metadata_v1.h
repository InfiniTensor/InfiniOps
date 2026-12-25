#pragma once
#include <infini/ops/runtime.h>
#include <cstdint>

namespace infini::ops::rules::block_metadata_detail {
inline bool reduced(DataType t) {
  return t == DataType::kFloat16 || t == DataType::kBFloat16;
}
inline bool fits(DataType t, std::int64_t id) {
  return t == DataType::kInt64 || (t == DataType::kInt32 && id >= INT32_MIN && id <= INT32_MAX);
}
inline bool block(const Tensor &indices, const Tensor &valid, std::int64_t length,
                  std::size_t tokens) {
  return length > 0 && tokens % length == 0 && indices.ndim() == 1 &&
         indices.size(0) == tokens / length && fits(indices.dtype(), 0) &&
         indices.IsContiguous() && valid.ndim() == 1 && valid.size(0) == tokens &&
         valid.dtype() == DataType::kInt8 && valid.IsContiguous();
}
} // namespace infini::ops::rules::block_metadata_detail
