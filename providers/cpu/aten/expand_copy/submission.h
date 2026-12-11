#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::cpu::aten {
INFINIOPS_INTERNAL void submit_expand_copy(
    const Tensor &input, const std::vector<std::int64_t> &size,
    bool implicit, const Tensor &out);
} // namespace infini::ops::cpu::aten
