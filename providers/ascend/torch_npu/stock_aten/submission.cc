#include "submission.h"
#include "../tensor_view.h"
#include "../../../common/aten/activation_submission.h"
#include "../../../common/aten/tensor_view.h"

#include <ATen/ops/expand_copy.h>
#include <ATen/ops/max_pool2d_with_indices.h>
#include <ATen/ops/native_batch_norm.h>
#include <ATen/ops/permute_copy.h>
#include <ATen/ops/relu.h>

namespace infini::ops::ascend::torch_npu {
namespace {
at::Tensor view(const Tensor &tensor, int ordinal) {
  const auto &shape = tensor.shape();
  const auto &strides = tensor.strides();
  const std::vector<std::int64_t> sizes(shape.begin(), shape.end());
  const std::vector<std::int64_t> steps(strides.begin(), strides.end());
  return borrowed_view(const_cast<void *>(tensor.data()), sizes, steps,
                       aten::scalar_type(tensor.dtype()), ordinal);
}

at::Tensor view(const Tensor &tensor) {
  return view(tensor, tensor.device().index());
}

std::optional<at::Tensor> optional_view(const std::optional<Tensor> &tensor, int ordinal) {
  return tensor ? std::optional<at::Tensor>{view(*tensor, ordinal)} : std::nullopt;
}

struct ActivationBackend {
  static c10_npu::NPUStreamGuard guard(const Context &context) {
    return c10_npu::NPUStreamGuard(external_stream(context.device.index(), context.stream));
  }

  static at::Tensor view(const Tensor &tensor) { return torch_npu::view(tensor); }
};

using Activations = aten::ActivationSubmission<ActivationBackend>;
} // namespace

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

void submit_relu(const Context &context, const Tensor &input, const Tensor &out) {
  const auto ordinal = context.device.index();
  const c10_npu::NPUStreamGuard guard(external_stream(ordinal, context.stream));
  auto result = view(out);
  at::relu_out(result, view(input));
}

void submit_native_batch_norm(const Context &context, const Tensor &input,
                              const std::optional<Tensor> &weight, const std::optional<Tensor> &bias,
                              const std::optional<Tensor> &running_mean,
                              const std::optional<Tensor> &running_var, bool training, double momentum,
                              double eps, const Tensor &out, const Tensor &save_mean,
                              const Tensor &save_invstd) {
  const auto ordinal = context.device.index();
  const c10_npu::NPUStreamGuard guard(external_stream(ordinal, context.stream));
  auto result = view(out);
  auto mean = view(save_mean);
  auto invstd = view(save_invstd);
  at::native_batch_norm_out(result, mean, invstd, view(input),
                            optional_view(weight, ordinal), optional_view(bias, ordinal),
                            optional_view(running_mean, ordinal), optional_view(running_var, ordinal),
                            training, momentum, eps);
}

void submit_permute_copy(const Context &context, const Tensor &input,
                         const std::vector<std::int64_t> &dims, const Tensor &out) {
  const auto ordinal = context.device.index();
  const c10_npu::NPUStreamGuard guard(external_stream(ordinal, context.stream));
  auto result = view(out);
  at::permute_copy_out(result, view(input), dims);
}

void submit_expand_copy(const Context &context, const Tensor &input,
                        const std::vector<std::int64_t> &size, bool implicit, const Tensor &out) {
  const auto ordinal = context.device.index();
  const c10_npu::NPUStreamGuard guard(external_stream(ordinal, context.stream));
  auto result = view(out);
  at::expand_copy_out(result, view(input), size, implicit);
}

void submit_max_pool2d_with_indices(const Context &context, const Tensor &input,
                                    const std::vector<std::int64_t> &kernel,
                                    const std::vector<std::int64_t> &stride,
                                    const std::vector<std::int64_t> &padding,
                                    const std::vector<std::int64_t> &dilation, bool ceil_mode,
                                    const Tensor &out, const Tensor &indices) {
  const auto ordinal = context.device.index();
  const c10_npu::NPUStreamGuard guard(external_stream(ordinal, context.stream));
  auto result = view(out);
  auto index_view = view(indices);
  at::max_pool2d_with_indices_out(result, index_view, view(input), kernel, stride,
                                 padding, dilation, ceil_mode);
}
} // namespace infini::ops::ascend::torch_npu
