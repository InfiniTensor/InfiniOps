#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::cpu::aten {
INFINIOPS_INTERNAL void submit_sigmoid(
    const Tensor &input, const Tensor &out);
} // namespace infini::ops::cpu::aten
