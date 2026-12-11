#include "submission.h"
#include "../tensor_view.h"
#include "../../../common/aten/activation_submission.h"

namespace infini::ops::cambricon::torch_mlu {
namespace {
struct Backend {
  static c10::StreamGuard guard(const Context &context) {
    return c10::StreamGuard(stream(context));
  }

  static at::Tensor view(const Tensor &tensor) { return torch_mlu::view(tensor); }
};

using Activations = aten::ActivationSubmission<Backend>;
} // namespace

void submit_relu(const Context &context, const Tensor &input, const Tensor &out) {
  Activations::relu(context, input, out);
}

void submit_hardsigmoid(const Context &context, const Tensor &input, const Tensor &out) {
  Activations::hardsigmoid(context, input, out);
}

void submit_sigmoid(const Context &context, const Tensor &input, const Tensor &out) {
  Activations::sigmoid(context, input, out);
}

void submit_silu(const Context &context, const Tensor &input, const Tensor &out) {
  Activations::silu(context, input, out);
}

void submit_gelu(const Context &context, const Tensor &input,
                 const std::string &approximate, const Tensor &out) {
  Activations::gelu(context, input, approximate, out);
}
} // namespace infini::ops::cambricon::torch_mlu
