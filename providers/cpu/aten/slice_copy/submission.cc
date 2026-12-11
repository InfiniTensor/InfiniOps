#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/slice_copy.h>

namespace infini::ops::cpu::aten {
void submit_slice_copy(
    const Tensor &input, std::int64_t dim, std::optional<std::int64_t> start,
    std::optional<std::int64_t> end, std::int64_t step, const Tensor &out) {
  auto source = view(input);
  auto result = view(out);
  at::slice_copy_out(result, source, dim, start, end, step);
}
} // namespace infini::ops::cpu::aten
