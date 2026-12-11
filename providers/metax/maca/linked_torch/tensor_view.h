#pragma once

#include <infini/ops/runtime.h>

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <optional>
#include <stdexcept>
#include <vector>

namespace infini::ops::metax::linked_torch {
inline at::ScalarType dtype(DataType type) {
  switch (type) {
  case DataType::kFloat16: return at::kHalf;
  case DataType::kBFloat16: return at::kBFloat16;
  case DataType::kFloat32: return at::kFloat;
  case DataType::kInt32: return at::kInt;
  default: throw std::invalid_argument("unsupported MetaX linked tensor dtype");
  }
}

inline at::Tensor view(const Tensor &tensor) {
  const auto shape = tensor.shape();
  const auto strides = tensor.strides();
  const std::vector<std::int64_t> sizes(shape.begin(), shape.end());
  const std::vector<std::int64_t> steps(strides.begin(), strides.end());
  const auto options = at::TensorOptions().dtype(dtype(tensor.dtype())).device(
      c10::Device(c10::DeviceType::CUDA, static_cast<c10::DeviceIndex>(tensor.device().index())));
  if (!tensor.numel())
    return at::empty_strided(sizes, steps, options);
  return at::from_blob(const_cast<void *>(tensor.data()), sizes, steps, options);
}

template <class T = at::Tensor>
std::optional<T> optional_view(const std::optional<Tensor> &tensor) {
  if (!tensor)
    return std::nullopt;
  return std::optional<T>(view(*tensor));
}

inline c10::cuda::CUDAStream stream(const Context &context) {
  return c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(context.stream),
                                         static_cast<c10::DeviceIndex>(context.device.index()));
}
} // namespace infini::ops::metax::linked_torch
