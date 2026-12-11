#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::cpu::aten {
INFINIOPS_INTERNAL void submit_convolution(
    const Tensor &input, const Tensor &weight, const std::optional<Tensor> &bias,
    const std::vector<std::int64_t> &stride, const std::vector<std::int64_t> &padding,
    const std::vector<std::int64_t> &dilation, bool transposed,
    const std::vector<std::int64_t> &output_padding, std::int64_t groups,
    const Tensor &out);
} // namespace infini::ops::cpu::aten
