#pragma once

#include <cnrt.h>
#include <cstddef>

namespace cambricon_add {
inline constexpr std::size_t residual_tile = 256;
} // namespace cambricon_add

void launch_cambricon_add_residual(const void *left, const void *right,
                                    void *out, std::size_t count, cnrtQueue_t queue);
