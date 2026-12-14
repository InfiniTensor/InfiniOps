#ifndef INFINI_OPS_ASCEND_MOE_TOKEN_UNPERMUTE_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_TOKEN_UNPERMUTE_KERNEL_H_

#include <stdexcept>

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_moe_token_unpermute.h"
#include "base/moe_token_unpermute.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<MoeTokenUnpermute, Device::Type::kAscend, 0>
    : public MoeTokenUnpermute {
 public:
  Operator(const Tensor tokens, const Tensor indices,
                    const std::optional<Tensor> probabilities, Tensor out)
      : MoeTokenUnpermute(tokens, indices, probabilities, out),
        tokens_(tokens),
        indices_(indices),
        out_(out),
        probabilities_(probabilities ? ascend::AclTensorCache(*probabilities)
                                     : ascend::AclTensorCache()) {
    const auto dtype = tokens.dtype();
    const auto device = tokens.device();
    if (device.type() != Device::Type::kAscend ||
        (dtype != DataType::kBFloat16 && dtype != DataType::kFloat16) ||
        tokens.ndim() != 2 || !tokens.IsContiguous() ||
        indices.device() != device || indices.dtype() != DataType::kInt32 ||
        !indices.IsContiguous() ||
        out.device() != device || out.dtype() != dtype || out.ndim() != 2 ||
        !out.IsContiguous() || out.size(1) != tokens.size(1) ||
        indices.ndim() != 1 || indices.size(0) != tokens.size(0) ||
        (probabilities &&
         (probabilities->device() != device || probabilities->dtype() != dtype ||
          !probabilities->IsContiguous() || probabilities->ndim() != 2 ||
          probabilities->size(0) != out.size(0) ||
          probabilities->numel() != tokens.size(0))) ||
        (!probabilities && out.size(0) != tokens.size(0))) {
      throw std::invalid_argument("unsupported Ascend MoeTokenUnpermute operands");
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive() || !executor_) return;
    tokens_.release();
    indices_.release();
    out_.release();
    probabilities_.release();
  }

  void operator()(const Tensor tokens, const Tensor indices,
                    const std::optional<Tensor> probabilities, Tensor out) const override {
    if (tokens.size(0) == 0) return;
    auto* x = tokens_.get(const_cast<void*>(tokens.data()));
    auto* ids = indices_.get(const_cast<void*>(indices.data()));
    auto* y = out_.get(out.data());
    auto* p = probabilities ? probabilities_.get(
                                  const_cast<void*>(probabilities->data()))
                            : nullptr;
    if (!executor_) {
      ascend::CheckAcl(aclnnMoeTokenUnpermuteGetWorkspaceSize(
          x, ids, p, /*paddedMode=*/false, nullptr, y,
          &workspace_size_, &executor_), "MoeTokenUnpermute workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "MoeTokenUnpermute repeatable executor");
    } else {
      ascend::CheckAcl(aclSetInputTensorAddr(
          executor_, 0, x, const_cast<void*>(tokens.data())),
          "MoeTokenUnpermute tokens address");
      ascend::CheckAcl(aclSetInputTensorAddr(
          executor_, 1, ids, const_cast<void*>(indices.data())),
          "MoeTokenUnpermute indices address");
      if (probabilities) {
        ascend::CheckAcl(aclSetInputTensorAddr(
            executor_, 2, p, const_cast<void*>(probabilities->data())),
            "MoeTokenUnpermute probabilities address");
      }
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 0, y, out.data()),
                       "MoeTokenUnpermute output address");
    }
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, workspace_size_, "moe_token_unpermute");
    ascend::CheckAcl(aclnnMoeTokenUnpermute(arena.buf, workspace_size_, executor_,
                                      stream),
                     "MoeTokenUnpermute execution");
  }

 private:
  mutable ascend::AclTensorCache tokens_;
  mutable ascend::AclTensorCache indices_;
  mutable ascend::AclTensorCache out_;
  mutable ascend::AclTensorCache probabilities_;
  mutable uint64_t workspace_size_ = 0;
  mutable aclOpExecutor* executor_ = nullptr;
};

}  // namespace infini::ops

#endif
