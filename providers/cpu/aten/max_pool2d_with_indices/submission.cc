#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/max_pool2d_with_indices.h>

namespace infini::ops::cpu::aten {
void submit_max_pool2d_with_indices(
    const Tensor &input, const std::vector<std::int64_t> &kernel,
    const std::vector<std::int64_t> &stride, const std::vector<std::int64_t> &padding,
    const std::vector<std::int64_t> &dilation, bool ceil_mode,
    const Tensor &out, const Tensor &indices) {
  auto source = view(input);
  auto result = view(out);
  auto indices_view = view(indices);
  at::max_pool2d_with_indices_out(result, indices_view, source, kernel, stride,
                                  padding, dilation, ceil_mode);
}
} // namespace infini::ops::cpu::aten
