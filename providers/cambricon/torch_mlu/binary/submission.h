#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::cambricon::torch_mlu {
INFINIOPS_INTERNAL void submit_add(const Tensor &input, const Tensor &other, double alpha,
                                  const Tensor &out);
INFINIOPS_INTERNAL void submit_mul(const Context &context, const Tensor &input,
                                  const Tensor &other, const Tensor &out);
INFINIOPS_INTERNAL void submit_matmul(const Context &context, const Tensor &input,
                                     const Tensor &other, const Tensor &out);
INFINIOPS_INTERNAL void submit_cat(const Context &context, const std::vector<Tensor> &inputs,
                                  std::int64_t dim, const Tensor &out);
} // namespace infini::ops::cambricon::torch_mlu
