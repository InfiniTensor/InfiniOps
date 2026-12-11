#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/hardsigmoid.h>

namespace infini::ops::cpu::aten {
void submit_hardsigmoid(
    const Tensor &input, const Tensor &out) {
  auto source = view(input);
  auto result = view(out);
  at::hardsigmoid_out(result, source);
}
} // namespace infini::ops::cpu::aten
