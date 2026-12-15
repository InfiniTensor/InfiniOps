#ifndef INFINI_OPS_ASCEND_MOE_GROUPED_MATMUL_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_GROUPED_MATMUL_KERNEL_H_

#include <stdexcept>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_grouped_matmul_v5.h"
#include "base/moe_grouped_matmul.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<MoeGroupedMatmul, Device::Type::kAscend, 0>
    : public MoeGroupedMatmul {
 public:
  static bool supports(const Tensor input, const Tensor weight,
                       const Tensor group_counts, Tensor out) {
    const auto device = input.device();
    const auto dtype = input.dtype();
    return device.type() == Device::Type::kAscend &&
           (dtype == DataType::kBFloat16 || dtype == DataType::kFloat16) &&
           input.ndim() == 2 && input.IsContiguous() &&
           weight.device() == device && weight.dtype() == dtype &&
           weight.ndim() == 3 &&
           // A packed [expert, in, out] allocation may be supplied as
           // a transposed view. BuildAclTensor swaps the last axes back.
           (weight.IsContiguous() ||
            (weight.strides()[1] == 1 &&
             weight.strides()[2] == static_cast<int64_t>(weight.size(1)) &&
             weight.strides()[0] ==
                 static_cast<int64_t>(weight.size(1) * weight.size(2)))) &&
           weight.size(0) > 0 && weight.size(1) > 0 && weight.size(2) > 0 &&
           group_counts.device() == device &&
           group_counts.dtype() == DataType::kInt64 &&
           group_counts.ndim() == 1 && group_counts.IsContiguous() &&
           group_counts.size(0) == weight.size(0) &&
           out.device() == device && out.dtype() == dtype &&
           out.ndim() == 2 && out.IsContiguous() &&
           input.size(0) == out.size(0) && input.size(1) == weight.size(2) &&
           out.size(1) == weight.size(1);
  }

  Operator(const Tensor input, const Tensor weight, const Tensor group_counts,
           Tensor out)
      : MoeGroupedMatmul(input, weight, group_counts, out),
        input_(input),
        weight_(weight, /*transpose_last2=*/true),
        counts_(group_counts),
        output_(out) {
    if (!supports(input, weight, group_counts, out)) {
      throw std::invalid_argument("unsupported Ascend MoeGroupedMatmul operands");
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive() || !executor_) return;
    input_.release();
    weight_.release();
    counts_.release();
    output_.release();
    aclDestroyTensorList(input_list_);
    aclDestroyTensorList(weight_list_);
    aclDestroyTensorList(output_list_);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  const Tensor group_counts, Tensor out) const override {
    if (input.size(0) == 0) return;
    auto* x = input_.get(const_cast<void*>(input.data()));
    auto* w = weight_.get(const_cast<void*>(weight.data()));
    auto* counts = counts_.get(const_cast<void*>(group_counts.data()));
    auto* y = output_.get(out.data());
    if (!executor_) {
      const aclTensor* inputs[]{x};
      const aclTensor* weights[]{w};
      const aclTensor* outputs[]{y};
      input_list_ = aclCreateTensorList(inputs, 1);
      weight_list_ = aclCreateTensorList(weights, 1);
      output_list_ = aclCreateTensorList(outputs, 1);
      constexpr int64_t kSingleOutput = 2;
      constexpr int64_t kGroupAlongRows = 0;
      constexpr int64_t kCounts = 1;
      ascend::CheckAcl(aclnnGroupedMatmulV5GetWorkspaceSize(
          input_list_, weight_list_, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, counts, nullptr, nullptr, nullptr, kSingleOutput,
          kGroupAlongRows, kCounts, 0, nullptr, output_list_, nullptr, nullptr,
          &workspace_size_, &executor_), "MoeGroupedMatmul workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "MoeGroupedMatmul repeatable executor");
    } else {
      // AclTensorCache updates the existing list members in place.
      ascend::CheckAcl(
          aclSetInputTensorAddr(executor_, 8, counts,
                                const_cast<void*>(group_counts.data())),
          "MoeGroupedMatmul counts address update");
    }
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, workspace_size_, "moe_grouped_matmul");
    ascend::CheckAcl(aclnnGroupedMatmulV5(arena.buf, workspace_size_, executor_,
                                        stream),
                     "MoeGroupedMatmul execution");
  }

 private:
  mutable ascend::AclTensorCache input_;
  mutable ascend::AclTensorCache weight_;
  mutable ascend::AclTensorCache counts_;
  mutable ascend::AclTensorCache output_;
  mutable aclTensorList* input_list_ = nullptr;
  mutable aclTensorList* weight_list_ = nullptr;
  mutable aclTensorList* output_list_ = nullptr;
  mutable uint64_t workspace_size_ = 0;
  mutable aclOpExecutor* executor_ = nullptr;
};

}  // namespace infini::ops

#endif
