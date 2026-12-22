#pragma once

#include "search.h"
#include <infini/ops/experimental/session.h>
#include <map>

namespace infini::ops::offline {

// A suggestion is only a candidate for a new, local trial. It is deliberately
// not an IOT1 artifact and cannot create a routing snapshot or carry a Plan.
using Suggestions = std::map<std::string, std::string>;

inline std::string suggestion_key(const experimental::tuning::DeviceTarget &target,
                                  const experimental::tuning::MeasurementProfile &profile,
                                  const std::string &deployment, const std::string &family,
                                  experimental::tuning::ExecutionMode mode, std::size_t workspace,
                                  const std::string &workload) {
  if (family.empty() || workload.empty() || target.physical_id.empty())
    throw std::invalid_argument("incomplete suggestion identity");
  // Ignore physical identity and context generation only in the offline index.
  // Keep logical ordinal, device type, ISA, runtime, features and exact workload.
  auto group = target;
  group.physical_id = family;
  group.context_generation = 0;
  const auto scope = profile.scope(group, deployment, mode, workspace);
  const auto bytes = "suggest-v1/" + std::to_string(scope.environment.size()) + ":" +
      scope.environment + "/" + std::to_string(static_cast<int>(scope.mode)) + "/" +
      std::to_string(workspace) + "/" + workload;
  constexpr char digits[] = "0123456789abcdef";
  std::string key;
  key.reserve(2 * bytes.size());
  for (unsigned char c : bytes) {
    key += digits[c >> 4];
    key += digits[c & 15];
  }
  return key;
}

// Restrict the search only when a qualified, non-default candidate is still
// present. A failed remeasurement keeps the product route. Unknown keys and
// missing providers use the caller's original search space unchanged.
inline bool apply_suggestion(const Suggestions &history, const std::string &key,
                             std::vector<std::string> &qualified_alternatives) {
  const auto it = history.find(key);
  if (it == history.end() || it->second.empty() ||
      std::find(qualified_alternatives.begin(), qualified_alternatives.end(), it->second) ==
          qualified_alternatives.end())
    return false;
  qualified_alternatives.assign(1, it->second);
  return true;
}

} // namespace infini::ops::offline
