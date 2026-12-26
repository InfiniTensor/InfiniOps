#pragma once
#include <cnrt.h>
#include <cstdint>

namespace tail_probe {
constexpr unsigned tile = 4096, prefix = 64;
// The second tile catches even a full-width 32-bit fill of a 16-bit tile.
constexpr unsigned words = prefix + 2 * tile;
constexpr std::uint16_t sentinel = 0xa55a;
void launch(std::uint16_t *output, cnrtQueue_t queue);
} // namespace tail_probe
