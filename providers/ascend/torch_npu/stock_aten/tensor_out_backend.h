#pragma once

#include "../tensor_view.h"
#include "../../../common/aten/tensor_view.h"

namespace infini::ops::ascend::torch_npu {

struct FrozenOutBackend {
  static c10_npu::NPUStreamGuard guard(const Context &context) {
    return c10_npu::NPUStreamGuard(external_stream(context.device.index(), context.stream));
  }

  static at::Tensor view(const Tensor &tensor) {
    return view(tensor, tensor.device().index());
  }

  static at::Tensor view(const Tensor &tensor, int ordinal) {
    const std::vector<std::int64_t> sizes(tensor.shape().begin(), tensor.shape().end());
    const std::vector<std::int64_t> strides(tensor.strides().begin(), tensor.strides().end());
    return borrowed_view(const_cast<void *>(tensor.data()), sizes, strides,
                         aten::scalar_type(tensor.dtype()), ordinal);
  }
};

} // namespace infini::ops::ascend::torch_npu
