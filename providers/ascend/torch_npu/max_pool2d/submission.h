#pragma once

#include <infini/ops/contracts/max_pool2d.h>

namespace infini::ops::ascend::torch_npu {

// The pinned values-only hook uses ATen copy semantics for its output.
INFINIOPS_INTERNAL void pool_values_and_copy(const Context &, const Tensor &input,
                                             const Tensor &output,
                                             const contracts::MaxPool2d::Attrs &);

} // namespace infini::ops::ascend::torch_npu
