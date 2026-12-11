#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/expand_copy.h>

namespace infini::ops::cpu::aten {
void submit_expand_copy(
    const Tensor &input, const std::vector<std::int64_t> &size,
    bool implicit, const Tensor &out) {
  auto source = view(input);
  auto result = view(out);
  at::expand_copy_out(result, source, size, implicit);
}
} // namespace infini::ops::cpu::aten
