#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/silu.h>

namespace infini::ops::cpu::aten {
void submit_silu(
    const Tensor &input, const Tensor &out) {
  auto source = view(input);
  auto result = view(out);
  at::silu_out(result, source);
}
} // namespace infini::ops::cpu::aten
