#pragma once
#include <infini/ops/runtime.h>

#include <ATen/ops/empty_strided.h>
#include <ATen/ops/from_blob.h>
#include <torch/version.h>

namespace infini::ops::aten {
inline at::ScalarType scalar_type(DataType dtype) {
  switch (dtype) {
  case DataType::kInt8: return at::kChar;
  case DataType::kInt16: return at::kShort;
  case DataType::kInt32: return at::kInt;
  case DataType::kInt64: return at::kLong;
  case DataType::kUInt8: return at::kByte;
#if TORCH_VERSION_MAJOR * 100 + TORCH_VERSION_MINOR >= 204
  case DataType::kUInt16: return at::ScalarType::UInt16;
  case DataType::kUInt32: return at::ScalarType::UInt32;
  case DataType::kUInt64: return at::ScalarType::UInt64;
#endif
  case DataType::kFloat16: return at::kHalf;
  case DataType::kBFloat16: return at::kBFloat16;
  case DataType::kFloat64: return at::kDouble;
  // The fixed Release wrapper uses Float for unmapped dtypes.
  default: return at::kFloat;
  }
}

template <class Shape, class Strides>
at::Tensor borrowed_view(const void *data, const Shape &shape, const Strides &strides,
                         DataType dtype, c10::Device device) {
  const std::vector<std::int64_t> sizes(shape.begin(), shape.end());
  const std::vector<std::int64_t> steps(strides.begin(), strides.end());
  const auto options = at::TensorOptions().device(device).dtype(scalar_type(dtype));
  for (const auto dimension : sizes)
    if (dimension == 0)
      return at::empty_strided(sizes, steps, options);
  return at::from_blob(const_cast<void *>(data), sizes, steps, options);
}

inline at::Tensor borrowed_view(const Tensor &tensor, c10::Device device) {
  return borrowed_view(tensor.data(), tensor.shape(), tensor.strides(), tensor.dtype(), device);
}
} // namespace infini::ops::aten
