#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace hygon_pilot {
struct Route {
  std::vector<std::size_t> slots;
  std::size_t legacy_default;
  std::vector<std::string> providers;
};

enum class AtenRoute { absent, present, optional };

inline bool matches(const Route &actual, const Route &expected) {
  return actual.slots == expected.slots &&
         actual.legacy_default == expected.legacy_default &&
         actual.providers == expected.providers;
}

inline bool matches_native_aten(const Route &actual, AtenRoute mode,
                                const std::string &native, const std::string &aten,
                                std::size_t aten_slot) {
  // Registry enumerates provider IDs lexicographically, independently of legacy indices.
  return (mode != AtenRoute::present && matches(actual, {{0}, 0, {native}})) ||
         (mode != AtenRoute::absent && matches(actual, {{0, aten_slot}, 0, {aten, native}}));
}
} // namespace hygon_pilot
