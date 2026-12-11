#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/matmul.h>

namespace infini::ops::cpu::aten {
void submit_matmul(
    const Tensor &input, const Tensor &other, const Tensor &out) {
  auto lhs = view(input);
  auto rhs = view(other);
  auto result = view(out);
  at::matmul_out(result, lhs, rhs);
}
} // namespace infini::ops::cpu::aten
