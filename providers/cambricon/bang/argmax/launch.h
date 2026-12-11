#pragma once

#include <cnrt.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops {
void CambriconArgmaxLaunch(cnrtQueue_t queue, const void *input, void *output,
                           std::int32_t count, std::size_t item_bytes,
                           std::uint32_t positive_infinity);
} // namespace infini::ops
