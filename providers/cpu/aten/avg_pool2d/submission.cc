#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/avg_pool2d.h>

namespace infini::ops::cpu::aten {
void submit_avg_pool2d(
    Tensor input, const std::vector<std::int64_t> &kernel,
    const std::vector<std::int64_t> &stride,
    const std::vector<std::int64_t> &padding, bool ceil_mode,
    bool count_include_pad, std::optional<std::int64_t> divisor, Tensor out) {
  auto source = view(input);
  auto result = view(out);
  at::avg_pool2d_out(result, source, kernel, stride, padding, ceil_mode,
                     count_include_pad, divisor);
}
} // namespace infini::ops::cpu::aten
