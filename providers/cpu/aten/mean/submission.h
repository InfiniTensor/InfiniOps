#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::cpu::aten {
INFINIOPS_INTERNAL void submit_mean(
    const Tensor &input, const std::optional<std::vector<std::int64_t>> &dim,
    bool keepdim, std::optional<DataType> dtype, const Tensor &out);

INFINIOPS_INTERNAL void submit_mean(
    const Tensor &input, std::optional<DataType> dtype, const Tensor &out);
} // namespace infini::ops::cpu::aten
