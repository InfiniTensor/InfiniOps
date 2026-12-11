#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/relu.h>

namespace infini::ops::cpu::aten {
void submit_relu(
    const Tensor &input, const Tensor &out) {
  auto source = view(input);
  auto result = view(out);
  at::relu_out(result, source);
}
} // namespace infini::ops::cpu::aten
