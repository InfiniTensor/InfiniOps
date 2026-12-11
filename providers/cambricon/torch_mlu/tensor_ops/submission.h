#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::cambricon::torch_mlu {
struct INFINIOPS_INTERNAL TensorOps {
  static void submit_softmax(const Context &context, const Tensor &input, std::int64_t dim,
                    std::optional<DataType> dtype, const Tensor &out);
  static void submit_convolution(
    const Context &context, const Tensor &input, const Tensor &weight,
    const std::optional<Tensor> &bias, const std::vector<std::int64_t> &stride,
    const std::vector<std::int64_t> &padding, const std::vector<std::int64_t> &dilation,
    bool transposed, const std::vector<std::int64_t> &output_padding,
    std::int64_t groups, const Tensor &out);
  static void submit_avg_pool2d(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &kernel,
    const std::vector<std::int64_t> &stride,
    const std::vector<std::int64_t> &padding, bool ceil_mode,
    bool count_include_pad, std::optional<std::int64_t> divisor, const Tensor &out);
  static void submit_clip(
    const Context &context, const Tensor &input, std::optional<double> min,
    std::optional<double> max, const Tensor &out);
  static void submit_clip(
    const Context &context, const Tensor &input, const std::optional<Tensor> &min,
    const std::optional<Tensor> &max, const Tensor &out);
  static void submit_expand_copy(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &size,
    bool implicit, const Tensor &out);
  static void submit_mean(
    const Context &context, const Tensor &input, const std::optional<std::vector<std::int64_t>> &dim,
    bool keepdim, std::optional<DataType> dtype, const Tensor &out);
  static void submit_mean(
    const Context &context, const Tensor &input, std::optional<DataType> dtype, const Tensor &out);
  static void submit_permute_copy(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &dims,
    const Tensor &out);
  static void submit_slice_copy(
    const Context &context, const Tensor &input, std::int64_t dim, std::optional<std::int64_t> start,
    std::optional<std::int64_t> end, std::int64_t step, const Tensor &out);
};
} // namespace infini::ops::cambricon::torch_mlu
