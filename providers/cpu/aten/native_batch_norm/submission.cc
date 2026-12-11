#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/native_batch_norm.h>

namespace infini::ops::cpu::aten {
void submit_native_batch_norm(
    const Tensor &input, const std::optional<Tensor> &weight,
    const std::optional<Tensor> &bias, const std::optional<Tensor> &running_mean,
    const std::optional<Tensor> &running_var, bool training, double momentum,
    double eps, const Tensor &out, const Tensor &save_mean, const Tensor &save_invstd) {
  auto source = view(input);
  auto result = view(out);
  auto mean = view(save_mean);
  auto invstd = view(save_invstd);
  auto at_weight = optional_view(weight);
  auto at_bias = optional_view(bias);
  auto at_running_mean = optional_view(running_mean);
  auto at_running_var = optional_view(running_var);
  at::native_batch_norm_out(result, mean, invstd, source, at_weight, at_bias,
                            at_running_mean, at_running_var, training, momentum, eps);
}
} // namespace infini::ops::cpu::aten
