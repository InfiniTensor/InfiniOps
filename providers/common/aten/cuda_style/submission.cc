#include "submission.h"

#include "../tensor_view.h"

#include <ATen/ops/add.h>
#include <ATen/ops/avg_pool2d.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/clip.h>
#include <ATen/ops/convolution.h>
#include <ATen/ops/expand_copy.h>
#include <ATen/ops/gelu.h>
#include <ATen/ops/hardsigmoid.h>
#include <ATen/ops/matmul.h>
#include <ATen/ops/max_pool2d_with_indices.h>
#include <ATen/ops/mean.h>
#include <ATen/ops/mul.h>
#include <ATen/ops/native_batch_norm.h>
#include <ATen/ops/permute_copy.h>
#include <ATen/ops/relu.h>
#include <ATen/ops/sigmoid.h>
#include <ATen/ops/silu.h>
#include <ATen/ops/slice_copy.h>
#include <ATen/ops/softmax.h>
#include <c10/cuda/CUDAGuard.h>

namespace infini::ops::aten::cuda_style {
namespace {
c10::Device cuda_device(int index) {
  return c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(index));
}

at::Tensor view(const Tensor &tensor) {
  return aten::borrowed_view(tensor, cuda_device(tensor.device().index()));
}

std::optional<at::Tensor> optional_view(const std::optional<Tensor> &tensor, c10::Device device) {
  return tensor ? std::optional<at::Tensor>{aten::borrowed_view(*tensor, device)} : std::nullopt;
}

std::optional<at::ScalarType> optional_dtype(std::optional<DataType> dtype) {
  return dtype ? std::optional<at::ScalarType>{aten::scalar_type(*dtype)} : std::nullopt;
}

c10::cuda::CUDAStream external_stream(const Context &context) {
  return c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(context.stream),
                                         cuda_device(context.device.index()).index());
}
} // namespace

void submit_add(int device_index, const BorrowedTensor &input,
                const BorrowedTensor &other, double alpha, const BorrowedTensor &out) {
  const auto device = cuda_device(device_index);
  const auto borrow = [device](const BorrowedTensor &tensor) {
    return aten::borrowed_view(tensor.data, tensor.shape, tensor.strides, tensor.dtype, device);
  };
  auto source = borrow(input);
  auto rhs = borrow(other);
  auto result = borrow(out);
  const auto scale = source.is_floating_point() ? at::Scalar(alpha)
                                               : at::Scalar(static_cast<int64_t>(alpha));
  at::add_out(result, source, rhs, scale);
}

void submit_mul(const Context &context, const Tensor &input, const Tensor &other,
                const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto result = view(out);
  at::mul_out(result, view(input), view(other));
}

void submit_relu(const Context &context, const Tensor &input, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto result = view(out);
  at::relu_out(result, view(input));
}

void submit_gelu(const Context &context, const Tensor &input, const std::string &approximate,
                 const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto result = view(out);
  at::gelu_out(result, view(input), approximate);
}

void submit_sigmoid(const Context &context, const Tensor &input, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto result = view(out);
  at::sigmoid_out(result, view(input));
}

void submit_silu(const Context &context, const Tensor &input, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto result = view(out);
  at::silu_out(result, view(input));
}

void submit_softmax(const Context &context, const Tensor &input, std::int64_t dim,
                    std::optional<DataType> dtype, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto result = view(out);
  at::softmax_out(result, view(input), dim, optional_dtype(dtype));
}

void submit_convolution(
    const Context &context, const Tensor &input, const Tensor &weight,
    const std::optional<Tensor> &bias, const std::vector<std::int64_t> &stride,
    const std::vector<std::int64_t> &padding, const std::vector<std::int64_t> &dilation,
    bool transposed, const std::vector<std::int64_t> &output_padding,
    std::int64_t groups, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto result = view(out);
  at::convolution_out(result, view(input), view(weight),
                      optional_view(bias, cuda_device(out.device().index())),
                      stride, padding, dilation, transposed, output_padding, groups);
}

void submit_native_batch_norm(
    const Context &context, const Tensor &input, const std::optional<Tensor> &weight,
    const std::optional<Tensor> &bias, const std::optional<Tensor> &running_mean,
    const std::optional<Tensor> &running_var, bool training, double momentum,
    double eps, const Tensor &out, const Tensor &save_mean, const Tensor &save_invstd) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  const auto device = cuda_device(context.device.index());
  auto result = view(out);
  auto mean = view(save_mean);
  auto invstd = view(save_invstd);
  at::native_batch_norm_out(result, mean, invstd, view(input),
      optional_view(weight, device), optional_view(bias, device),
      optional_view(running_mean, device), optional_view(running_var, device),
      training, momentum, eps);
}

void submit_max_pool2d_with_indices(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &kernel,
    const std::vector<std::int64_t> &stride, const std::vector<std::int64_t> &padding,
    const std::vector<std::int64_t> &dilation, bool ceil_mode, const Tensor &out, const Tensor &indices) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto result = view(out);
  auto index_view = view(indices);
  at::max_pool2d_with_indices_out(result, index_view, view(input),
                                 kernel, stride, padding, dilation, ceil_mode);
}

void submit_avg_pool2d(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &kernel,
    const std::vector<std::int64_t> &stride,
    const std::vector<std::int64_t> &padding, bool ceil_mode,
    bool count_include_pad, std::optional<std::int64_t> divisor, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto source = view(input);
  auto result = view(out);
  at::avg_pool2d_out(result, source, kernel, stride, padding, ceil_mode,
                     count_include_pad, divisor);
}

void submit_cat(
    const Context &context, const std::vector<Tensor> &tensors, std::int64_t dim, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  const auto device = cuda_device(context.device.index());
  std::vector<at::Tensor> inputs;
  inputs.reserve(tensors.size());
  for (const auto &tensor : tensors)
    inputs.push_back(aten::borrowed_view(tensor, device));
  auto result = view(out);
  at::cat_out(result, inputs, dim);
}

void submit_clip(
    const Context &context, const Tensor &input, std::optional<double> min,
    std::optional<double> max, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto source = view(input);
  auto result = view(out);
  const auto bound = [](std::optional<double> value) {
    return value ? std::optional<at::Scalar>{at::Scalar(*value)} : std::nullopt;
  };
  at::clip_out(result, source, bound(min), bound(max));
}

void submit_clip(
    const Context &context, const Tensor &input, const std::optional<Tensor> &min,
    const std::optional<Tensor> &max, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto source = view(input);
  auto result = view(out);
  auto lower = optional_view(min, cuda_device(context.device.index()));
  auto upper = optional_view(max, cuda_device(context.device.index()));
  at::clip_out(result, source, lower, upper);
}

void submit_expand_copy(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &size,
    bool implicit, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto source = view(input);
  auto result = view(out);
  at::expand_copy_out(result, source, size, implicit);
}

void submit_hardsigmoid(
    const Context &context, const Tensor &input, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto source = view(input);
  auto result = view(out);
  at::hardsigmoid_out(result, source);
}

void submit_matmul(
    const Context &context, const Tensor &input, const Tensor &other, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto lhs = view(input);
  auto rhs = view(other);
  auto result = view(out);
  at::matmul_out(result, lhs, rhs);
}

void submit_mean(
    const Context &context, const Tensor &input, const std::optional<std::vector<std::int64_t>> &dim,
    bool keepdim, std::optional<DataType> dtype, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto source = view(input);
  auto result = view(out);
  const auto dimensions = dim ? std::optional<at::IntArrayRef>{*dim} : std::nullopt;
  at::mean_out(result, source, dimensions, keepdim, optional_dtype(dtype));
}

void submit_mean(
    const Context &context, const Tensor &input, std::optional<DataType> dtype, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto source = view(input);
  auto result = view(out);
  at::mean_out(result, source, optional_dtype(dtype));
}

void submit_permute_copy(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &dims,
    const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto source = view(input);
  auto result = view(out);
  at::permute_copy_out(result, source, dims);
}

void submit_slice_copy(
    const Context &context, const Tensor &input, std::int64_t dim, std::optional<std::int64_t> start,
    std::optional<std::int64_t> end, std::int64_t step, const Tensor &out) {
  const c10::cuda::CUDAStreamGuard guard(external_stream(context));
  auto source = view(input);
  auto result = view(out);
  at::slice_copy_out(result, source, dim, start, end, step);
}
} // namespace infini::ops::aten::cuda_style
