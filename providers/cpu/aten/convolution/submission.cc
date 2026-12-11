#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/convolution.h>

namespace infini::ops::cpu::aten {
void submit_convolution(
    const Tensor &input, const Tensor &weight, const std::optional<Tensor> &bias,
    const std::vector<std::int64_t> &stride, const std::vector<std::int64_t> &padding,
    const std::vector<std::int64_t> &dilation, bool transposed,
    const std::vector<std::int64_t> &output_padding, std::int64_t groups,
    const Tensor &out) {
  auto source = view(input);
  auto filter = view(weight);
  auto result = view(out);
  auto bias_view = optional_view(bias);
  at::convolution_out(result, source, filter, bias_view, stride, padding,
                      dilation, transposed, output_padding, groups);
}
} // namespace infini::ops::cpu::aten
