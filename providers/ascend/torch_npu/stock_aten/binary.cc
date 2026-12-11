#include "binary.h"
#include "tensor_out_backend.h"
#include "../../../common/aten/binary_submission.h"

namespace infini::ops::ascend::torch_npu {
namespace {
using Binary = aten::BinarySubmission<FrozenOutBackend>;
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
} // namespace infini::ops::ascend::torch_npu
