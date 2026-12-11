#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/permute_copy.h>

namespace infini::ops::cpu::aten {
void submit_permute_copy(
    const Tensor &input, const std::vector<std::int64_t> &dims,
    const Tensor &out) {
  auto source = view(input);
  auto result = view(out);
  at::permute_copy_out(result, source, dims);
}
} // namespace infini::ops::cpu::aten
