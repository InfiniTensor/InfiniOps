#include "tensor_ops.h"
#include "tensor_out_backend.h"
#include "../../../common/aten/tensor_ops_submission.h"

namespace infini::ops::ascend::torch_npu {
namespace {
using Submit = aten::TensorOpsSubmission<FrozenOutBackend>;
} // namespace

void TensorOps::submit_softmax(const Context &context, const Tensor &input, std::int64_t dim,
                    std::optional<DataType> dtype, const Tensor &out) {
  Submit::submit_softmax(context, input, dim, dtype, out);
}

void TensorOps::submit_convolution(
    const Context &context, const Tensor &input, const Tensor &weight,
    const std::optional<Tensor> &bias, const std::vector<std::int64_t> &stride,
    const std::vector<std::int64_t> &padding, const std::vector<std::int64_t> &dilation,
    bool transposed, const std::vector<std::int64_t> &output_padding,
    std::int64_t groups, const Tensor &out) {
  Submit::submit_convolution(context, input, weight, bias, stride, padding, dilation, transposed, output_padding, groups, out);
}

void TensorOps::submit_avg_pool2d(
    const Context &context, const Tensor &input, const std::vector<std::int64_t> &kernel,
    const std::vector<std::int64_t> &stride,
    const std::vector<std::int64_t> &padding, bool ceil_mode,
    bool count_include_pad, std::optional<std::int64_t> divisor, const Tensor &out) {
  Submit::submit_avg_pool2d(context, input, kernel, stride, padding, ceil_mode, count_include_pad, divisor, out);
}

void TensorOps::submit_clip(
    const Context &context, const Tensor &input, std::optional<double> min,
    std::optional<double> max, const Tensor &out) {
  Submit::submit_clip(context, input, min, max, out);
}

void TensorOps::submit_clip(
    const Context &context, const Tensor &input, const std::optional<Tensor> &min,
    const std::optional<Tensor> &max, const Tensor &out) {
  Submit::submit_clip(context, input, min, max, out);
}

void TensorOps::submit_mean(
    const Context &context, const Tensor &input, const std::optional<std::vector<std::int64_t>> &dim,
    bool keepdim, std::optional<DataType> dtype, const Tensor &out) {
  Submit::submit_mean(context, input, dim, keepdim, dtype, out);
}

void TensorOps::submit_mean(
    const Context &context, const Tensor &input, std::optional<DataType> dtype, const Tensor &out) {
  Submit::submit_mean(context, input, dtype, out);
}

void TensorOps::submit_slice_copy(
    const Context &context, const Tensor &input, std::int64_t dim, std::optional<std::int64_t> start,
    std::optional<std::int64_t> end, std::int64_t step, const Tensor &out) {
  Submit::submit_slice_copy(context, input, dim, start, end, step, out);
}
} // namespace infini::ops::ascend::torch_npu
