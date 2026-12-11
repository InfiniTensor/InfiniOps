#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::cpu {
INFINIOPS_INTERNAL void submit_fill(double value, const Tensor &out);
} // namespace infini::ops::cpu
