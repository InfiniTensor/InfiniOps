#pragma once

#include "../common/unary_geometry.h"

namespace infini::ops::cpu {
INFINIOPS_INTERNAL void submit_silu(const void *input, void *out, DataType dtype, UnaryLayout layout);
} // namespace infini::ops::cpu
