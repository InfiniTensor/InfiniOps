#include "submission.h"
#include "../tensor_view.h"
#include "../../../common/aten/binary_submission.h"

namespace infini::ops::cambricon::torch_mlu {
namespace {
struct Backend {
  static c10::StreamGuard guard(const Context &context) {
    return c10::StreamGuard(stream(context));
  }
  static at::Tensor view(const Tensor &tensor) { return torch_mlu::view(tensor); }
  static at::Tensor view(const Tensor &tensor, int ordinal) {
    return torch_mlu::view(tensor, static_cast<c10::DeviceIndex>(ordinal));
  }
};

using Binary = aten::BinarySubmission<Backend>;
} // namespace

void submit_add(const Tensor &input, const Tensor &other, double alpha, const Tensor &out) {
  Binary::add(input, other, alpha, out);
}

void submit_mul(const Context &context, const Tensor &input,
                const Tensor &other, const Tensor &out) {
  Binary::mul(context, input, other, out);
}

void submit_matmul(const Context &context, const Tensor &input,
                   const Tensor &other, const Tensor &out) {
  Binary::matmul(context, input, other, out);
}

void submit_cat(const Context &context, const std::vector<Tensor> &inputs,
                std::int64_t dim, const Tensor &out) {
  Binary::cat(context, inputs, dim, out);
}
} // namespace infini::ops::cambricon::torch_mlu
