#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/mean.h>

namespace infini::ops::cpu::aten {
void submit_mean(
    const Tensor &input, const std::optional<std::vector<std::int64_t>> &dim,
    bool keepdim, std::optional<DataType> dtype, const Tensor &out) {
  auto source = view(input);
  auto result = view(out);
  const auto dimensions = dim ? std::optional<at::IntArrayRef>{*dim} : std::nullopt;
  at::mean_out(result, source, dimensions, keepdim, optional_dtype(dtype));
}

void submit_mean(
    const Tensor &input, std::optional<DataType> dtype, const Tensor &out) {
  auto source = view(input);
  auto result = view(out);
  at::mean_out(result, source, optional_dtype(dtype));
}
} // namespace infini::ops::cpu::aten
