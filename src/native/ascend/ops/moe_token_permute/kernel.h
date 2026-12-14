#ifndef INFINI_OPS_ASCEND_MOE_TOKEN_PERMUTE_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_TOKEN_PERMUTE_KERNEL_H_

#include <stdexcept>

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_moe_token_permute.h"
#include "base/moe_token_permute.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<MoeTokenPermute, Device::Type::kAscend, 0>
    : public MoeTokenPermute {
 public:
  Operator(const Tensor tokens, const Tensor indices,
                  Tensor out, Tensor sorted_indices)
      : MoeTokenPermute(tokens, indices, out, sorted_indices),
        tokens_(tokens),
        indices_(indices),
        out_(out),
        tail_(sorted_indices) {
    const auto dtype = tokens.dtype();
    const auto device = tokens.device();
    if (device.type() != Device::Type::kAscend ||
        (dtype != DataType::kBFloat16 && dtype != DataType::kFloat16) ||
        tokens.ndim() != 2 || !tokens.IsContiguous() ||
        indices.device() != device || indices.dtype() != DataType::kInt32 ||
        !indices.IsContiguous() ||
        out.device() != device || out.dtype() != dtype || out.ndim() != 2 ||
        !out.IsContiguous() || out.size(1) != tokens.size(1) ||
        (indices.ndim() != 1 && indices.ndim() != 2) ||
        indices.size(0) != tokens.size(0) || indices.numel() != out.size(0) ||
        sorted_indices.device() != device ||
        sorted_indices.dtype() != DataType::kInt32 ||
        sorted_indices.ndim() != 1 || !sorted_indices.IsContiguous() ||
        sorted_indices.size(0) != out.size(0)) {
      throw std::invalid_argument("unsupported Ascend MoeTokenPermute operands");
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive() || !executor_) return;
    tokens_.release();
    indices_.release();
    out_.release();
    tail_.release();
  }

  void operator()(const Tensor tokens, const Tensor indices,
                  Tensor out, Tensor sorted_indices) const override {
    if (tokens.size(0) == 0) return;
    auto* x = tokens_.get(const_cast<void*>(tokens.data()));
    auto* ids = indices_.get(const_cast<void*>(indices.data()));
    auto* y = out_.get(out.data());
    auto* sorted = tail_.get(sorted_indices.data());
    if (!executor_) {
      ascend::CheckAcl(aclnnMoeTokenPermuteGetWorkspaceSize(
          x, ids, static_cast<int64_t>(out.size(0)), /*paddedMode=*/false,
          y, sorted, &workspace_size_, &executor_), "MoeTokenPermute workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "MoeTokenPermute repeatable executor");
    } else {
      ascend::CheckAcl(aclSetInputTensorAddr(
          executor_, 0, x, const_cast<void*>(tokens.data())),
          "MoeTokenPermute tokens address");
      ascend::CheckAcl(aclSetInputTensorAddr(
          executor_, 1, ids, const_cast<void*>(indices.data())),
          "MoeTokenPermute indices address");
      ascend::CheckAcl(aclSetOutputTensorAddr(
          executor_, 1, sorted, sorted_indices.data()),
          "MoeTokenPermute sorted indices address");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 0, y, out.data()),
                       "MoeTokenPermute output address");
    }
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, workspace_size_, "moe_token_permute");
    ascend::CheckAcl(aclnnMoeTokenPermute(arena.buf, workspace_size_, executor_,
                                      stream),
                     "MoeTokenPermute execution");
  }

 private:
  mutable ascend::AclTensorCache tokens_;
  mutable ascend::AclTensorCache indices_;
  mutable ascend::AclTensorCache out_;
  mutable ascend::AclTensorCache tail_;
  mutable uint64_t workspace_size_ = 0;
  mutable aclOpExecutor* executor_ = nullptr;
};

}  // namespace infini::ops

#endif
