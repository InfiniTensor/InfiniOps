#pragma once
#include "../../../../providers/common/cuda_style/fused_add_rms_norm/qualification.h"

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support fused_add_rms_norm_v1(
    const Context &context, const Tensor &input, const Tensor &residual,
    const std::optional<Tensor> &weight, float) {
  return cuda_style::qualify_nvidia_fused_add_rms_norm(context, input, residual, weight);
}
} // namespace infini::ops::compat::native_qualification
