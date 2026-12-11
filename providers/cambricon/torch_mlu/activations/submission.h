#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::cambricon::torch_mlu {
INFINIOPS_INTERNAL void submit_relu(const Context &context, const Tensor &input, const Tensor &out);
INFINIOPS_INTERNAL void submit_hardsigmoid(const Context &context, const Tensor &input, const Tensor &out);
INFINIOPS_INTERNAL void submit_sigmoid(const Context &context, const Tensor &input, const Tensor &out);
INFINIOPS_INTERNAL void submit_silu(const Context &context, const Tensor &input, const Tensor &out);
INFINIOPS_INTERNAL void submit_gelu(const Context &context, const Tensor &input,
                 const std::string &approximate, const Tensor &out);
} // namespace infini::ops::cambricon::torch_mlu
