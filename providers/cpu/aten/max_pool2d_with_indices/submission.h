#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::cpu::aten {
INFINIOPS_INTERNAL void submit_max_pool2d_with_indices(
    const Tensor &input, const std::vector<std::int64_t> &kernel,
    const std::vector<std::int64_t> &stride, const std::vector<std::int64_t> &padding,
    const std::vector<std::int64_t> &dilation, bool ceil_mode,
    const Tensor &out, const Tensor &indices);
} // namespace infini::ops::cpu::aten
