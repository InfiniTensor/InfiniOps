#pragma once

#include <infini/ops/experimental/device_target.h>
#include <acl/acl.h>
#include <optional>
#include <unistd.h>

// CANN 8.2 runtime/dev.h. Logical device ordinals may be remapped.
extern "C" int32_t rtGetDevicePhyIdByIndex(uint32_t index, uint32_t *physical);

namespace infini::ops::selection {
static constexpr auto target_type = Device::Type::kAscend;
static inline std::optional<experimental::tuning::DeviceTarget> identify_target(Device device) {
  int32_t current, major, minor, patch;
  uint32_t physical;
  char host[256]{};
  const auto *soc = aclrtGetSocName();
  if (!soc || !*soc || aclrtGetDevice(&current) != ACL_SUCCESS || device.index() != current ||
      rtGetDevicePhyIdByIndex(current, &physical) != 0 ||
      aclrtGetVersion(&major, &minor, &patch) != ACL_SUCCESS ||
      gethostname(host, sizeof(host) - 1) || !*host)
    return std::nullopt;
  return experimental::tuning::DeviceTarget{
      device, std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch),
      soc, std::string(host) + "/" + std::to_string(physical), 0, {}};
}
} // namespace infini::ops::selection
