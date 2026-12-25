#pragma once

#include "../common/binary_geometry.h"

namespace infini::ops::cpu {
INFINIOPS_INTERNAL void submit_add(const void *input, const void *other, void *out, DataType dtype,
                                   double alpha, std::size_t count, std::size_t rank,
                                   BinaryLayout layout);
} // namespace infini::ops::cpu
