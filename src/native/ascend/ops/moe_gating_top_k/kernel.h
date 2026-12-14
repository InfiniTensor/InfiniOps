#ifndef INFINI_OPS_ASCEND_MOE_GATING_TOP_K_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_GATING_TOP_K_KERNEL_H_

#include <stdexcept>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_moe_gating_top_k.h"
#include "base/moe_gating_top_k.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<MoeGatingTopK, Device::Type::kAscend, 0>
    : public MoeGatingTopK {
 public:
  static bool supports(const Tensor logits, bool, Tensor weights,
                       Tensor experts, Tensor scratch) {
    const auto device = logits.device();
    const auto dtype = logits.dtype();
    return device.type() == Device::Type::kAscend &&
           (dtype == DataType::kBFloat16 || dtype == DataType::kFloat16) &&
           logits.ndim() == 2 && logits.IsContiguous() &&
           weights.device() == device && weights.dtype() == dtype &&
           weights.ndim() == 2 && weights.IsContiguous() &&
           weights.size(0) == logits.size(0) && weights.size(1) > 0 &&
           weights.size(1) <= logits.size(1) &&
           experts.device() == device && experts.dtype() == DataType::kInt32 &&
           experts.shape() == weights.shape() && experts.IsContiguous() &&
           scratch.device() == device && scratch.dtype() == DataType::kFloat32 &&
           scratch.shape() == logits.shape() && scratch.IsContiguous();
  }

  Operator(const Tensor logits, bool renormalize, Tensor weights,
           Tensor experts, Tensor scratch)
      : MoeGatingTopK(logits, renormalize, weights, experts, scratch),
        logits_(logits),
        weights_(weights),
        experts_(experts),
        scratch_(scratch),
        renormalize_(renormalize) {
    if (!supports(logits, renormalize, weights, experts, scratch)) {
      throw std::invalid_argument("unsupported Ascend MoeGatingTopK operands");
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive() || !executor_) return;
    logits_.release();
    weights_.release();
    experts_.release();
    scratch_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor logits, bool renormalize, Tensor weights,
                  Tensor experts, Tensor scratch) const override {
    if (renormalize != renormalize_) {
      throw std::invalid_argument("MoeGatingTopK renormalization changed");
    }
    if (logits.size(0) == 0) return;
    auto* x = logits_.get(const_cast<void*>(logits.data()));
    auto* scores = weights_.get(weights.data());
    auto* ids = experts_.get(experts.data());
    auto* temp = scratch_.get(scratch.data());
    if (!executor_) {
      constexpr int64_t kOneGroup = 1;
      constexpr int64_t kSelectByGroupTopScores = 1;
      constexpr int64_t kSoftmax = 0;
      ascend::CheckAcl(aclnnMoeGatingTopKGetWorkspaceSize(
          x, nullptr, weights.size(1), kOneGroup, kOneGroup,
          kSelectByGroupTopScores, renormalize_, kSoftmax,
          /*outFlag=*/false, /*routedScalingFactor=*/1.0, /*eps=*/1e-20,
          scores, ids, temp, &workspace_size_, &executor_),
          "MoeGatingTopK workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "MoeGatingTopK repeatable executor");
    } else {
      ascend::CheckAcl(aclSetInputTensorAddr(
          executor_, 0, x, const_cast<void*>(logits.data())),
          "MoeGatingTopK logits address update");
      ascend::CheckAcl(aclSetOutputTensorAddr(
          executor_, 0, scores, weights.data()),
          "MoeGatingTopK weights address update");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 1, ids, experts.data()),
                       "MoeGatingTopK indices address update");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 2, temp, scratch.data()),
                       "MoeGatingTopK scratch address update");
    }
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size_,
                                                    "moe_gating_top_k");
    ascend::CheckAcl(aclnnMoeGatingTopK(arena.buf, workspace_size_, executor_,
                                       stream),
                     "MoeGatingTopK execution");
  }

 private:
  mutable ascend::AclTensorCache logits_;
  mutable ascend::AclTensorCache weights_;
  mutable ascend::AclTensorCache experts_;
  mutable ascend::AclTensorCache scratch_;
  bool renormalize_;
  mutable uint64_t workspace_size_ = 0;
  mutable aclOpExecutor* executor_ = nullptr;
};

}  // namespace infini::ops

#endif
