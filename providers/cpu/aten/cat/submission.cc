#include "submission.h"
#include "../tensor_view.h"

#include <ATen/ops/cat.h>

namespace infini::ops::cpu::aten {
void submit_cat(
    const std::vector<Tensor> &tensors, std::int64_t dim, const Tensor &out) {
  std::vector<at::Tensor> inputs;
  inputs.reserve(tensors.size());
  for (const auto &tensor : tensors)
    inputs.push_back(view(tensor));
  auto result = view(out);
  at::cat_out(result, inputs, dim);
}
} // namespace infini::ops::cpu::aten
