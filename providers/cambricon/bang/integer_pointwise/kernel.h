#pragma once

#include <cnrt.h>
#include <cstddef>
#include <cstdint>

namespace infini::ops::cambricon::integer {
void compare(const void *input, void *out, std::size_t count, std::int64_t threshold,
             bool less_than, cnrtQueue_t stream);
void subtract(const void *input, void *out, std::size_t count, std::int64_t value,
              cnrtQueue_t stream);
void logical_or(const void *input, const void *other, void *out, std::size_t count,
                cnrtQueue_t stream);
} // namespace infini::ops::cambricon::integer
