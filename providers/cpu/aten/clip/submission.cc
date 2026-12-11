#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/clip.h>

namespace infini::ops::cpu::aten {
void submit_clip(
    const Tensor &input, std::optional<double> min,
    std::optional<double> max, const Tensor &out) {
  auto source = view(input);
  auto result = view(out);
  const auto bound = [](std::optional<double> value) {
    return value ? std::optional<at::Scalar>{at::Scalar(*value)} : std::nullopt;
  };
  at::clip_out(result, source, bound(min), bound(max));
}

void submit_clip(
    const Tensor &input, const std::optional<Tensor> &min,
    const std::optional<Tensor> &max, const Tensor &out) {
  auto source = view(input);
  auto result = view(out);
  auto lower = optional_view(min);
  auto upper = optional_view(max);
  at::clip_out(result, source, lower, upper);
}
} // namespace infini::ops::cpu::aten
