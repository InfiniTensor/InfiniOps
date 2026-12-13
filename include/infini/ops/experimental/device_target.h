#pragma once

#include <infini/ops/runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <set>
#include <stdexcept>

namespace infini::ops::experimental::tuning {

// Device facts are collected by the platform at worker initialization.
// The owner changes context_generation whenever the context is replaced.
struct DeviceTarget {
  Device device;
  std::string runtime;
  std::string architecture;
  std::string physical_id;
  std::uint64_t context_generation = 0;
  std::set<std::string> features;

  // Preserve the v1 artifact codec. Frame fields so delimiters in vendor
  // identifiers cannot alias another platform, context or deployment.
  std::string environment(const std::string &deployment) const {
    std::string result = "target-v1/";
    const auto append = [&](const std::string &field) {
      if (field.empty())
        throw std::invalid_argument("empty target identity field");
      result += std::to_string(field.size()) + ":" + field;
    };
    append(deployment);
    append(std::to_string(static_cast<int>(device.type())));
    append(std::to_string(device.index()));
    append(runtime);
    append(architecture);
    append(physical_id);
    append(std::to_string(context_generation));
    for (const auto &feature : features)
      append(feature);
    return result;
  }
};

// Ordered by the product profile, never by registration or filesystem order.
// A compatible image and mode are explicit claims by the implementation
// package. The profile must first verify the artifact and numerical policy.
struct QualifiedImage {
  std::string provider_id;
  Device::Type device_type{};
  std::string runtime;
  std::string architecture;
  std::set<std::string> required_features;
  std::size_t workspace_bytes = 0;
  bool graph_qualified = false;

  bool matches(const DeviceTarget &target) const {
    if (provider_id.empty() || device_type != target.device.type() ||
        runtime != target.runtime || architecture != target.architecture)
      return false;
    for (const auto &feature : required_features)
      if (!target.features.count(feature))
        return false;
    return true;
  }
};

} // namespace infini::ops::experimental::tuning
