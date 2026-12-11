#pragma once

#include "../common/unary_geometry.h"

namespace infini::ops::cpu {
INFINIOPS_INTERNAL void submit_relu(const void *input, void *out, DataType dtype,
                                    UnaryLayout layout, bool snapshot_input);
} // namespace infini::ops::cpu
