#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/gelu.h>

namespace infini::ops::cpu::aten {
void submit_gelu(
    const Tensor &input, const std::string &approximate, const Tensor &out) {
  auto source = view(input);
  auto result = view(out);
  at::gelu_out(result, source, approximate);
}
} // namespace infini::ops::cpu::aten
