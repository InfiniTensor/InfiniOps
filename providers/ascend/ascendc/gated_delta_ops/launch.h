#pragma once

#include <algorithm>
#include <cstdint>

namespace infini_gdr {
struct LaunchBlocks {
  std::uint32_t pairs;
  std::uint32_t finish;
};

// The optional static profile certifies a vector launch cap for a given
// AI core count. Never infer a vector count from the AI count.
inline std::uint32_t launch_limit(std::uint32_t actual, std::uint32_t expected = 0,
                                  std::uint32_t vectors = 0) {
  if (!expected && !vectors) return actual;
  return actual && actual == expected ? vectors : 0;
}

// Inputs are positive and products are bounded by the provider's numel checks.
inline LaunchBlocks launch_blocks(std::uint32_t limit, std::uint64_t groups,
                                  std::uint64_t tiles, std::uint64_t tokens) {
  const std::uint64_t vectors = limit;
  // Paired tiles give one owner per 32-byte BF16 output block. A trailing
  // half block can share a write unit with the next row, so serialize it.
  const auto pairs = (tiles % 2) ? 1 : std::min(vectors, groups * (tiles / 2));
  const auto finish = std::min(vectors, (groups * tokens + 7) / 8);
  return {static_cast<std::uint32_t>(pairs), static_cast<std::uint32_t>(finish)};
}
} // namespace infini_gdr
