#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::ascend::torch_npu {
INFINIOPS_INTERNAL void submit_hardsigmoid(const Context &context, const Tensor &input, const Tensor &out);
INFINIOPS_INTERNAL void submit_sigmoid(const Context &context, const Tensor &input, const Tensor &out);
INFINIOPS_INTERNAL void submit_silu(const Context &context, const Tensor &input, const Tensor &out);
INFINIOPS_INTERNAL void submit_gelu(const Context &context, const Tensor &input,
                 const std::string &approximate, const Tensor &out);

INFINIOPS_INTERNAL void submit_relu(const Context &, const Tensor &input, const Tensor &out);
INFINIOPS_INTERNAL void submit_native_batch_norm(
    const Context &, const Tensor &input, const std::optional<Tensor> &weight,
    const std::optional<Tensor> &bias, const std::optional<Tensor> &running_mean,
    const std::optional<Tensor> &running_var, bool training, double momentum, double eps,
    const Tensor &out, const Tensor &save_mean, const Tensor &save_invstd);
INFINIOPS_INTERNAL void submit_permute_copy(
    const Context &, const Tensor &input, const std::vector<std::int64_t> &dims, const Tensor &out);
INFINIOPS_INTERNAL void submit_expand_copy(
    const Context &, const Tensor &input, const std::vector<std::int64_t> &size, bool implicit,
    const Tensor &out);
INFINIOPS_INTERNAL void submit_max_pool2d_with_indices(
    const Context &, const Tensor &input, const std::vector<std::int64_t> &kernel,
    const std::vector<std::int64_t> &stride, const std::vector<std::int64_t> &padding,
    const std::vector<std::int64_t> &dilation, bool ceil_mode, const Tensor &out, const Tensor &indices);
} // namespace infini::ops::ascend::torch_npu
