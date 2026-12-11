#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/sigmoid.h>

namespace infini::ops::cpu::aten {
void submit_sigmoid(
    const Tensor &input, const Tensor &out) {
  auto source = view(input);
  auto result = view(out);
  at::sigmoid_out(result, source);
}
} // namespace infini::ops::cpu::aten
