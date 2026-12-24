#pragma once

#include <cstdint>
#include <limits>
#include <vector>

namespace infini::ops::nvidia_flashattention {

// The pinned launchers round lengths up in signed int arithmetic.
inline constexpr int kLengthTile = 128;
inline constexpr int kMaxLength = std::numeric_limits<int>::max() - (kLengthTile - 1);

inline constexpr int rounded_length(int length) {
  return ((length + (kLengthTile - 1)) / kLengthTile) * kLengthTile;
}

inline bool supported_window(const std::vector<std::int64_t> &window) {
  return window.size() == 2 &&
         ((window[0] == -1 && window[1] == -1) ||
          (window[0] >= 0 && window[0] <= kMaxLength && window[1] == 0));
}

inline bool supported_kv_options(const std::vector<std::int64_t> &window, double softcap,
                                 std::int64_t splits) {
  return supported_window(window) && softcap == 0.0 && splits >= 0 && splits <= 128;
}

// Called after layout checks establish that the physical capacity fits.
// Without a length tensor every sequence consumes that entire capacity.
inline constexpr bool supported_kv_bound(std::int64_t bound, std::uint64_t capacity, bool has_lengths) {
  return bound == 0 || (bound > 0 && bound <= kMaxLength &&
         std::uint64_t(bound) <= capacity && (has_lengths || std::uint64_t(bound) == capacity));
}

} // namespace infini::ops::nvidia_flashattention
