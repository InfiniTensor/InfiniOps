#pragma once

#include "tensor_view.h"

#include <ATen/ops/avg_pool2d.h>
#include <ATen/ops/clip.h>
#include <ATen/ops/convolution.h>
#include <ATen/ops/expand_copy.h>
#include <ATen/ops/mean.h>
#include <ATen/ops/permute_copy.h>
#include <ATen/ops/slice_copy.h>
#include <ATen/ops/softmax.h>

namespace infini::ops::aten {

template <class Backend> struct TensorOpsSubmission {
  static void submit_softmax(const Context &context, const Tensor &input, std::int64_t dim,
                    std::optional<DataType> dtype, const Tensor &out) {
    const auto guard = Backend::guard(context);
    auto result = Backend::view(out);
    at::softmax_out(result, Backend::view(input), dim, optional_dtype(dtype));
  }

  static void submit_convolution(
    const Context &context, const Tensor &input, const Tensor &weight,
    const std::optional<Tensor> &bias, const std::vector<std::int64_t> &stride,
    const std::vector<std::int64_t> &padding, const std::vector<std::int64_t> &dilation,
    bool transposed, const std::vector<std::int64_t> &output_padding,
    std::int64_t groups, const Tensor &out) {
    const auto guard = Backend::guard(context);
    auto result = Backend::view(out);
    at::convolution_out(result, Backend::view(input), Backend::view(weight),
                        optional_view(bias, context.device.index()),
                        stride, padding, dilation, transposed, output_padding, groups);
  }

  static void submit_avg_pool2d(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &kernel,
    const std::vector<std::int64_t> &stride,
    const std::vector<std::int64_t> &padding, bool ceil_mode,
    bool count_include_pad, std::optional<std::int64_t> divisor, const Tensor &out) {
    const auto guard = Backend::guard(context);
    auto source = Backend::view(input);
    auto result = Backend::view(out);
    at::avg_pool2d_out(result, source, kernel, stride, padding, ceil_mode,
                       count_include_pad, divisor);
  }

  static void submit_clip(
    const Context &context, const Tensor &input, std::optional<double> min,
    std::optional<double> max, const Tensor &out) {
    const auto guard = Backend::guard(context);
    auto source = Backend::view(input);
    auto result = Backend::view(out);
    const auto bound = [](std::optional<double> value) {
      return value ? std::optional<at::Scalar>{at::Scalar(*value)} : std::nullopt;
    };
    at::clip_out(result, source, bound(min), bound(max));
  }

  static void submit_clip(
    const Context &context, const Tensor &input, const std::optional<Tensor> &min,
    const std::optional<Tensor> &max, const Tensor &out) {
    const auto guard = Backend::guard(context);
    auto source = Backend::view(input);
    auto result = Backend::view(out);
    auto lower = optional_view(min, context.device.index());
    auto upper = optional_view(max, context.device.index());
    at::clip_out(result, source, lower, upper);
  }

  static void submit_expand_copy(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &size,
    bool implicit, const Tensor &out) {
    const auto guard = Backend::guard(context);
    auto source = Backend::view(input);
    auto result = Backend::view(out);
    at::expand_copy_out(result, source, size, implicit);
  }

  static void submit_mean(
    const Context &context, const Tensor &input, const std::optional<std::vector<std::int64_t>> &dim,
    bool keepdim, std::optional<DataType> dtype, const Tensor &out) {
    const auto guard = Backend::guard(context);
    auto source = Backend::view(input);
    auto result = Backend::view(out);
    const auto dimensions = dim ? std::optional<at::IntArrayRef>{*dim} : std::nullopt;
    at::mean_out(result, source, dimensions, keepdim, optional_dtype(dtype));
  }

  static void submit_mean(
    const Context &context, const Tensor &input, std::optional<DataType> dtype, const Tensor &out) {
    const auto guard = Backend::guard(context);
    auto source = Backend::view(input);
    auto result = Backend::view(out);
    at::mean_out(result, source, optional_dtype(dtype));
  }

  static void submit_permute_copy(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &dims,
    const Tensor &out) {
    const auto guard = Backend::guard(context);
    auto source = Backend::view(input);
    auto result = Backend::view(out);
    at::permute_copy_out(result, source, dims);
  }

  static void submit_slice_copy(
    const Context &context, const Tensor &input, std::int64_t dim, std::optional<std::int64_t> start,
    std::optional<std::int64_t> end, std::int64_t step, const Tensor &out) {
    const auto guard = Backend::guard(context);
    auto source = Backend::view(input);
    auto result = Backend::view(out);
    at::slice_copy_out(result, source, dim, start, end, step);
  }

private:
  static std::optional<at::Tensor> optional_view(const std::optional<Tensor> &tensor,
                                                int ordinal) {
    return tensor ? std::optional<at::Tensor>{Backend::view(*tensor, ordinal)} : std::nullopt;
  }

  static std::optional<at::ScalarType> optional_dtype(std::optional<DataType> dtype) {
    return dtype ? std::optional<at::ScalarType>{scalar_type(*dtype)} : std::nullopt;
  }
};

} // namespace infini::ops::aten
