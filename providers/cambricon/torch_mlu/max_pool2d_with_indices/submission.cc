#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/max_pool2d_with_indices.h>

namespace infini::ops::cambricon::torch_mlu {
void submit_max_pool2d_with_indices(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &kernel,
    const std::vector<std::int64_t> &stride, const std::vector<std::int64_t> &padding,
    const std::vector<std::int64_t> &dilation, bool ceil_mode,
    const Tensor &out, const Tensor &indices) {
  const c10::StreamGuard guard(stream(context));
  auto result = view(out);
  auto index_view = view(indices);
  at::max_pool2d_with_indices_out(result, index_view, view(input), kernel, stride,
                                  padding, dilation, ceil_mode);
}
} // namespace infini::ops::cambricon::torch_mlu
