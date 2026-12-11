#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::cpu {
INFINIOPS_INTERNAL void submit_separate_table_rope(const Tensor &x, const Tensor &positions,
                                                    const Tensor &sine, const Tensor &cosine,
                                                    bool neox, const Tensor &y);
} // namespace infini::ops::cpu
