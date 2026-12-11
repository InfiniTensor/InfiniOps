#pragma once

#include <infini/ops/runtime.h>

#include <optional>
#include <vector>

namespace infini::ops::aten::cuda_style {
struct BorrowedTensor {
  const void *data;
  const Tensor::Shape &shape;
  const Tensor::Strides &strides;
  DataType dtype;
};

INFINIOPS_INTERNAL void submit_add(int device_index, const BorrowedTensor &input,
                                  const BorrowedTensor &other, double alpha,
                                  const BorrowedTensor &out);
INFINIOPS_INTERNAL void submit_mul(const Context &context, const Tensor &input,
                                  const Tensor &other, const Tensor &out);
INFINIOPS_INTERNAL void submit_relu(const Context &context, const Tensor &input,
                                    const Tensor &out);
INFINIOPS_INTERNAL void submit_gelu(const Context &context, const Tensor &input,
                                    const std::string &approximate, const Tensor &out);
INFINIOPS_INTERNAL void submit_sigmoid(const Context &context, const Tensor &input,
                                       const Tensor &out);
INFINIOPS_INTERNAL void submit_silu(const Context &context, const Tensor &input,
                                    const Tensor &out);
INFINIOPS_INTERNAL void submit_softmax(const Context &context, const Tensor &input,
                                       std::int64_t dim, std::optional<DataType> dtype,
                                       const Tensor &out);
INFINIOPS_INTERNAL void submit_convolution(
    const Context &context, const Tensor &input, const Tensor &weight,
    const std::optional<Tensor> &bias, const std::vector<std::int64_t> &stride,
    const std::vector<std::int64_t> &padding, const std::vector<std::int64_t> &dilation,
    bool transposed, const std::vector<std::int64_t> &output_padding,
    std::int64_t groups, const Tensor &out);

INFINIOPS_INTERNAL void submit_native_batch_norm(
    const Context &context, const Tensor &input, const std::optional<Tensor> &weight,
    const std::optional<Tensor> &bias, const std::optional<Tensor> &running_mean,
    const std::optional<Tensor> &running_var, bool training, double momentum,
    double eps, const Tensor &out, const Tensor &save_mean, const Tensor &save_invstd);

INFINIOPS_INTERNAL void submit_max_pool2d_with_indices(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &kernel,
    const std::vector<std::int64_t> &stride, const std::vector<std::int64_t> &padding,
    const std::vector<std::int64_t> &dilation, bool ceil_mode, const Tensor &out, const Tensor &indices);

INFINIOPS_INTERNAL void submit_avg_pool2d(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &kernel,
    const std::vector<std::int64_t> &stride,
    const std::vector<std::int64_t> &padding, bool ceil_mode,
    bool count_include_pad, std::optional<std::int64_t> divisor, const Tensor &out);

INFINIOPS_INTERNAL void submit_cat(
    const Context &context, const std::vector<Tensor> &tensors, std::int64_t dim, const Tensor &out);

INFINIOPS_INTERNAL void submit_clip(
    const Context &context, const Tensor &input, std::optional<double> min,
    std::optional<double> max, const Tensor &out);

INFINIOPS_INTERNAL void submit_clip(
    const Context &context, const Tensor &input, const std::optional<Tensor> &min,
    const std::optional<Tensor> &max, const Tensor &out);

INFINIOPS_INTERNAL void submit_expand_copy(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &size,
    bool implicit, const Tensor &out);

INFINIOPS_INTERNAL void submit_hardsigmoid(
    const Context &context, const Tensor &input, const Tensor &out);

INFINIOPS_INTERNAL void submit_matmul(
    const Context &context, const Tensor &input, const Tensor &other, const Tensor &out);

INFINIOPS_INTERNAL void submit_mean(
    const Context &context, const Tensor &input, const std::optional<std::vector<std::int64_t>> &dim,
    bool keepdim, std::optional<DataType> dtype, const Tensor &out);

INFINIOPS_INTERNAL void submit_mean(
    const Context &context, const Tensor &input, std::optional<DataType> dtype, const Tensor &out);

INFINIOPS_INTERNAL void submit_permute_copy(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &dims,
    const Tensor &out);

INFINIOPS_INTERNAL void submit_slice_copy(
    const Context &context, const Tensor &input, std::int64_t dim, std::optional<std::int64_t> start,
    std::optional<std::int64_t> end, std::int64_t step, const Tensor &out);
} // namespace infini::ops::aten::cuda_style
