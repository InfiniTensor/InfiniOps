#pragma once

#include <infini/ops/detail/device_properties.h>
#include <infini/ops/runtime.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace infini::ops::hygon {

inline Support qualify_add(const Context &context, const Tensor &input,
                           const Tensor &other, const Tensor &out) {
  const auto count = out.numel();
  if (context.device.type() != Device::Type::kHygon)
    return Support::No("Hygon Add requires a Hygon context");
  // Shapes, dtype equality, scalar range and exact-alias metadata are checked
  // by the public contract before this implementation-specific qualification.
  switch (out.dtype()) {
  case DataType::kFloat16:
  case DataType::kBFloat16:
  case DataType::kFloat32:
  case DataType::kFloat64:
  case DataType::kInt8:
  case DataType::kInt16:
  case DataType::kInt32:
  case DataType::kInt64:
  case DataType::kUInt8:
  case DataType::kUInt16:
  case DataType::kUInt32:
  case DataType::kUInt64:
    break;
  default:
    return Support::No("Hygon Add requires a numeric storage dtype");
  }

  constexpr auto max_elements =
      std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (count > max_elements)
    return Support::No("Hygon Add exceeds the native index range");

  int current = -1;
  device_properties::LaunchLimits<cudaDeviceProp> properties{};
  if (cudaGetDevice(&current) != cudaSuccess ||
      current != context.device.index() ||
      !device_properties::read(properties, current, cudaGetDeviceProperties, cudaSuccess) ||
      properties.maxThreadsPerBlock < 128 || properties.maxGridSize[0] <= 0)
    return Support::No("Hygon Add requires its owning device");

  const auto block = properties.maxThreadsPerBlock >= 256 ? 256 : 128;
  if (count && (count - 1) / block + 1 > static_cast<std::size_t>(properties.maxGridSize[0]))
    return Support::No("Hygon Add exceeds the native grid range");
  return Support::Yes();
}

} // namespace infini::ops::hygon
