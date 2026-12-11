#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::cpu::aten {
INFINIOPS_INTERNAL void submit_gelu(
    const Tensor &input, const std::string &approximate, const Tensor &out);
} // namespace infini::ops::cpu::aten
