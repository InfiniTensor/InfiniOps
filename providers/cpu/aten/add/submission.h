#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::cpu::aten {
INFINIOPS_INTERNAL void submit_add(
    const Tensor &input, const Tensor &other, double alpha, const Tensor &out);
} // namespace infini::ops::cpu::aten
