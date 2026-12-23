#ifndef INFINI_OPS_ASCEND_TRANSPOSE_BATCH_MAT_MUL_KERNEL_H_
#define INFINI_OPS_ASCEND_TRANSPOSE_BATCH_MAT_MUL_KERNEL_H_

#include <memory>
#include <stdexcept>

#include "base/transpose_batch_mat_mul.h"
#include "operator.h"

#if __has_include("aclnnop/aclnn_transpose_batch_mat_mul.h")
#include "aclnnop/aclnn_transpose_batch_mat_mul.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#endif

namespace infini::ops {

template <>
class Operator<TransposeBatchMatMul, Device::Type::kAscend, 0>
    : public TransposeBatchMatMul {
 public:
  static bool supports(const Tensor input, const Tensor weight, Tensor output) {
    return supports(input, weight, false, output);
  }

  static bool supports(const Tensor input, const Tensor weight,
                       bool transpose_rhs, Tensor output) {
    const size_t contraction_axis = transpose_rhs ? 2 : 1;
    const size_t output_axis = transpose_rhs ? 1 : 2;
    return input.device().type() == Device::Type::kAscend &&
           input.device() == weight.device() &&
           input.device() == output.device() &&
           (input.dtype() == DataType::kBFloat16 ||
            input.dtype() == DataType::kFloat16) &&
           input.dtype() == weight.dtype() && input.dtype() == output.dtype() &&
           input.ndim() == 3 && weight.ndim() == 3 && input.IsContiguous() &&
           weight.IsContiguous() && output.IsContiguous() &&
           input.numel() != 0 && weight.numel() != 0 &&
           input.shape()[1] == weight.shape()[0] &&
           input.shape()[2] == weight.shape()[contraction_axis] &&
           output.shape() == Tensor::Shape{input.shape()[0], input.shape()[1],
                                           weight.shape()[output_axis]};
  }

  Operator(const Tensor input, const Tensor weight, Tensor output)
      : Operator(input, weight, false, output) {}

  Operator(const Tensor input, const Tensor weight, bool transpose_rhs,
           Tensor output)
      : TransposeBatchMatMul(input, weight, transpose_rhs, output) {
    if (!supports(input, weight, transpose_rhs, output)) {
      throw std::invalid_argument("unsupported Ascend TransposeBatchMatMul");
    }
    input_ = ascend::AclTensorCache(input);
    weight_ = ascend::AclTensorCache(weight);
    output_ = ascend::AclTensorCache(output);
    const int64_t transpose[] = {1, 0, 2};
    const int64_t rhs_permutation[] = {0, transpose_rhs ? 2 : 1,
                                       transpose_rhs ? 1 : 2};
    transpose_.reset(aclCreateIntArray(transpose, 3));
    rhs_permutation_.reset(aclCreateIntArray(rhs_permutation, 3));
    if (!transpose_ || !rhs_permutation_) {
      throw std::runtime_error(
          "TransposeBatchMatMul permutation allocation failed");
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    input_.release();
    weight_.release();
    output_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  Tensor output) const override {
    (*this)(input, weight, false, output);
  }

  void operator()(const Tensor input, const Tensor weight, bool,
                  Tensor output) const override {
    auto* src = const_cast<void*>(input.data());
    auto* rhs = const_cast<void*>(weight.data());
    auto* dst = output.data();
    auto* acl_input = input_.get(src);
    auto* acl_weight = weight_.get(rhs);
    auto* acl_output = output_.get(dst);
    if (!executor_) {
      ascend::CheckAcl(
          aclnnTransposeBatchMatMulGetWorkspaceSize(
              acl_input, acl_weight, nullptr, nullptr, transpose_.get(),
              rhs_permutation_.get(), transpose_.get(), 0, 1, acl_output,
              &workspace_size_, &executor_),
          "TransposeBatchMatMul workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "TransposeBatchMatMul repeatable executor");
    } else {
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 0, acl_input, src),
                       "TransposeBatchMatMul input address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 1, acl_weight, rhs),
                       "TransposeBatchMatMul weight address");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 0, acl_output, dst),
                       "TransposeBatchMatMul output address");
    }
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size_,
                                                    "transpose_batch_mat_mul");
    ascend::CheckAcl(aclnnTransposeBatchMatMul(arena.buf, workspace_size_,
                                               executor_, stream),
                     "TransposeBatchMatMul execution");
  }

 private:
  struct ReleaseIntArray {
    void operator()(aclIntArray* array) const {
      if (ascend::IsAclRuntimeAlive()) aclDestroyIntArray(array);
    }
  };

  std::unique_ptr<aclIntArray, ReleaseIntArray> transpose_, rhs_permutation_;

  mutable ascend::AclTensorCache input_, weight_, output_;

  mutable aclOpExecutor* executor_{nullptr};

  mutable uint64_t workspace_size_{0};
};

}  // namespace infini::ops

#endif
