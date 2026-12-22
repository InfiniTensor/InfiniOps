#pragma once
#include <infini/ops/experimental/device_target.h>
#include <cuda_runtime.h>
#include <optional>

namespace infini::ops::selection {
static constexpr auto target_type = Device::Type::kHygon;
static inline std::optional<experimental::tuning::DeviceTarget> identify_target(Device device) {
  int current = -1, runtime = 0, driver = 0;
  cudaDeviceProp props{};
  if (cudaGetDevice(&current) != cudaSuccess || current != device.index() ||
      cudaGetDeviceProperties(&props, current) != cudaSuccess ||
      cudaDriverGetVersion(&driver) != cudaSuccess ||
      cudaRuntimeGetVersion(&runtime) != cudaSuccess)
    return std::nullopt;
  std::string uuid;
  constexpr char digits[] = "0123456789abcdef";
  for (unsigned char b : props.uuid.bytes) {
    uuid += digits[b >> 4];
    uuid += digits[b & 15];
  }
  if (uuid == std::string(32, '0')) return std::nullopt;
  return experimental::tuning::DeviceTarget{
      device, std::to_string(runtime) + "/" + std::to_string(driver),
      props.name, uuid, 0, {}};
}
} // namespace infini::ops::selection
