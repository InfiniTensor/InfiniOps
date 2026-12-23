#pragma once
#include <infini/ops/experimental/device_target.h>
#include <optional>

namespace infini::ops::selection {
static constexpr auto target_type = Device::Type::kCpu;
static inline std::optional<experimental::tuning::DeviceTarget> identify_target(Device device) {
  if (device.type() != target_type) return std::nullopt;
  // CPU decisions are local to one host deployment, never exported as a fleet profile.
  return experimental::tuning::DeviceTarget{
      device, "native", std::to_string(sizeof(void *) * 8), "local", 0, {}};
}
} // namespace infini::ops::selection
