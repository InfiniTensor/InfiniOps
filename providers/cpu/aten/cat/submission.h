#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::cpu::aten {
INFINIOPS_INTERNAL void submit_cat(
    const std::vector<Tensor> &tensors, std::int64_t dim, const Tensor &out);
} // namespace infini::ops::cpu::aten
