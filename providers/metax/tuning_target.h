#pragma once

#include <infini/ops/experimental/device_target.h>
#include <mcr/mc_runtime.h>
#include <optional>

namespace infini::ops::selection {
static constexpr auto target_type = Device::Type::kMetax;
static inline std::optional<experimental::tuning::DeviceTarget> identify_target(Device device) {
  int current, driver, runtime;
  mcDeviceProp_t props{};
  if (mcGetDevice(&current) != mcSuccess || device.index() != current ||
      mcGetDeviceProperties(&props, current) != mcSuccess ||
      mcDriverGetVersion(&driver) != mcSuccess ||
      mcRuntimeGetVersion(&runtime) != mcSuccess)
    return std::nullopt;
  std::string uuid;
  constexpr char digits[] = "0123456789abcdef";
  for (unsigned char b : props.uuid.bytes) {
    uuid += digits[b >> 4];
    uuid += digits[b & 15];
  }
  if (uuid == std::string(32, '0')) return std::nullopt;
  // Only stateless device-code variants are eligible; no retained MACA context.
  return experimental::tuning::DeviceTarget{
      device, std::to_string(runtime) + "/" + std::to_string(driver),
      std::to_string(props.major) + "." + std::to_string(props.minor), uuid, 0, {}};
}
} // namespace infini::ops::selection
