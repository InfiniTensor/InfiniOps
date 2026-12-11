#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::cpu::aten {
INFINIOPS_INTERNAL void submit_softmax(
    const Tensor &input, std::int64_t dim, std::optional<DataType> dtype, const Tensor &out);
} // namespace infini::ops::cpu::aten
