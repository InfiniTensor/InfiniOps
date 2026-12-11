#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/add.h>

namespace infini::ops::cpu::aten {
void submit_add(
    const Tensor &input, const Tensor &other, double alpha, const Tensor &out) {
  auto lhs = view(input);
  auto rhs = view(other);
  auto result = view(out);
  const auto scale = lhs.is_floating_point() ? at::Scalar(alpha)
                                           : at::Scalar(static_cast<std::int64_t>(alpha));
  at::add_out(result, lhs, rhs, scale);
}
} // namespace infini::ops::cpu::aten
