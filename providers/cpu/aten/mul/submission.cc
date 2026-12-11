#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/mul.h>

namespace infini::ops::cpu::aten {
void submit_mul(
    const Tensor &input, const Tensor &other, const Tensor &out) {
  auto lhs = view(input);
  auto rhs = view(other);
  auto result = view(out);
  at::mul_out(result, lhs, rhs);
}
} // namespace infini::ops::cpu::aten
