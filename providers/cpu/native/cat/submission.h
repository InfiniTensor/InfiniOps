#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::cpu {
INFINIOPS_INTERNAL void submit_cat(const std::vector<Tensor> &inputs, std::size_t axis, const Tensor &out);
} // namespace infini::ops::cpu
