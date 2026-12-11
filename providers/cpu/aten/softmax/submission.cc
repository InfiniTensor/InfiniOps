#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/softmax.h>

namespace infini::ops::cpu::aten {
void submit_softmax(
    const Tensor &input, std::int64_t dim, std::optional<DataType> dtype, const Tensor &out) {
  auto source = view(input);
  auto result = view(out);
  at::softmax_out(result, source, dim, optional_dtype(dtype));
}
} // namespace infini::ops::cpu::aten
