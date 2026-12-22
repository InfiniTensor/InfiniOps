#pragma once

#include <infini/ops/experimental/device_target.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <optional>

namespace infini::ops::selection {
static constexpr auto target_type = Device::Type::kNvidia;
static inline std::optional<experimental::tuning::DeviceTarget> identify_target(Device device) {
  int current, driver, runtime;
  cudaDeviceProp props{};
  if (cudaGetDevice(&current) != cudaSuccess || device.index() != current ||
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
  // Only stateless device-code variants are eligible; no retained CUcontext.
  return experimental::tuning::DeviceTarget{
      device, std::to_string(runtime) + "/" + std::to_string(driver),
      std::to_string(props.major) + "." + std::to_string(props.minor), uuid, 0, {}};
}
} // namespace infini::ops::selection
