#pragma once

#include <cnrt.h>
#include <cstddef>
#include <cstdint>

namespace infini::ops::cambricon::integer {
void compare(const void *input, void *out, std::size_t count, std::int64_t threshold,
             bool less_than, cnrtQueue_t stream);
void subtract(const void *input, void *out, std::size_t count, std::int64_t value,
              cnrtQueue_t stream);
void difference(const void *lhs, const void *rhs, void *out, std::size_t count,
                bool wide, cnrtQueue_t stream);
void floor_divide(const void *, void *, std::size_t, bool, std::int64_t, cnrtQueue_t);
void equal(const void *, void *, std::size_t, std::int64_t, cnrtQueue_t);
inline constexpr int mask_limit = 16384;
void row_indices(const void *, void *, std::size_t, bool, cnrtQueue_t);
void logical_or(const void *input, const void *other, void *out, std::size_t count,
                cnrtQueue_t stream);
} // namespace infini::ops::cambricon::integer
