#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::cpu::aten {
INFINIOPS_INTERNAL void submit_slice_copy(
    const Tensor &input, std::int64_t dim, std::optional<std::int64_t> start,
    std::optional<std::int64_t> end, std::int64_t step, const Tensor &out);
} // namespace infini::ops::cpu::aten
