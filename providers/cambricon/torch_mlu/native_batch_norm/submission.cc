#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/native_batch_norm.h>

namespace infini::ops::cambricon::torch_mlu {
void submit_native_batch_norm(
    const Context &context, const Tensor &input, const std::optional<Tensor> &weight,
    const std::optional<Tensor> &bias, const std::optional<Tensor> &running_mean,
    const std::optional<Tensor> &running_var, bool training, double momentum,
    double eps, const Tensor &out, const Tensor &save_mean, const Tensor &save_invstd) {
  const c10::StreamGuard guard(stream(context));
  const auto ordinal = static_cast<c10::DeviceIndex>(context.device.index());
  auto result = view(out);
  auto mean = view(save_mean);
  auto invstd = view(save_invstd);
  at::native_batch_norm_out(result, mean, invstd, view(input),
                            optional_view(weight, ordinal), optional_view(bias, ordinal),
                            optional_view(running_mean, ordinal), optional_view(running_var, ordinal),
                            training, momentum, eps);
}
} // namespace infini::ops::cambricon::torch_mlu
