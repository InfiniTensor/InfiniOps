#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::cpu::aten {
INFINIOPS_INTERNAL void submit_clip(
    const Tensor &input, std::optional<double> min,
    std::optional<double> max, const Tensor &out);

INFINIOPS_INTERNAL void submit_clip(
    const Tensor &input, const std::optional<Tensor> &min,
    const std::optional<Tensor> &max, const Tensor &out);
} // namespace infini::ops::cpu::aten
