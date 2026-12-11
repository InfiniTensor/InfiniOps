#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::cpu::aten {
INFINIOPS_INTERNAL void submit_native_batch_norm(
    const Tensor &input, const std::optional<Tensor> &weight,
    const std::optional<Tensor> &bias, const std::optional<Tensor> &running_mean,
    const std::optional<Tensor> &running_var, bool training, double momentum,
    double eps, const Tensor &out, const Tensor &save_mean, const Tensor &save_invstd);
} // namespace infini::ops::cpu::aten
