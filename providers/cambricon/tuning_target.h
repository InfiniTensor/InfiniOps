#pragma once

#include <infini/ops/experimental/device_target.h>
#include <cnrt.h>
#include <optional>

namespace infini::ops::selection {
static constexpr auto target_type = Device::Type::kCambricon;
static inline std::optional<experimental::tuning::DeviceTarget> identify_target(Device device) {
  int current, major, minor, patch, driver_major, driver_minor, driver_patch;
  cnrtDeviceProp_t props{};
  if (device.type() != Device::Type::kCambricon ||
      cnrtGetDevice(&current) != cnrtSuccess || current != device.index() ||
      cnrtGetDeviceProperties(&props, current) != cnrtSuccess || !props.name[0] ||
      cnrtGetLibVersion(&major, &minor, &patch) != cnrtSuccess ||
      cnrtDriverGetVersion(&driver_major, &driver_minor, &driver_patch) != cnrtSuccess)
    return std::nullopt;
  std::string uuid;
  constexpr char digits[] = "0123456789abcdef";
  for (unsigned char b : props.uuid.uuid) {
    uuid += digits[b >> 4];
    uuid += digits[b & 15];
  }
  if (uuid.find_first_not_of('0') == std::string::npos)
    return std::nullopt;
  const auto version = [](int a, int b, int c) {
    return std::to_string(a) + "." + std::to_string(b) + "." + std::to_string(c);
  };
  return experimental::tuning::DeviceTarget{
      device, version(major, minor, patch) + "/" + version(driver_major, driver_minor, driver_patch),
      props.name, uuid, 0, {}};
}
} // namespace infini::ops::selection
