#ifndef INFINI_OPS_ASCEND_NPU_MOE_GATING_TOP_K_KERNEL_H_
#define INFINI_OPS_ASCEND_NPU_MOE_GATING_TOP_K_KERNEL_H_

#include <stdexcept>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_moe_gating_top_k.h"
#include "base/npu_moe_gating_top_k.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<NpuMoeGatingTopK, Device::Type::kAscend, 0>
    : public NpuMoeGatingTopK {
 public:
  Operator(const Tensor x, const int64_t k, const std::optional<Tensor> bias,
           const std::optional<Tensor> input_ids,
           const std::optional<Tensor> tid2eid, const int64_t k_group,
           const int64_t group_count, const int64_t group_select_mode,
           const int64_t renorm, const int64_t norm_type, const bool out_flag,
           const double routed_scaling_factor, const double eps, Tensor weights,
           Tensor experts, Tensor scratch)
      : Operator(x, renorm != 0, weights, experts, scratch) {
    if (weights.ndim() != 2 || k != static_cast<int64_t>(weights.size(1)) ||
        bias || input_ids || tid2eid || k_group != 1 || group_count != 1 ||
        (group_select_mode != 0 && group_select_mode != 1) ||
        (renorm != 0 && renorm != 1) || norm_type != 0 || out_flag ||
        routed_scaling_factor != 1.0 || eps != 1e-20)
      throw std::invalid_argument("unsupported NpuMoeGatingTopK configuration");
  }
  void operator()(const Tensor x, const int64_t k,
                  const std::optional<Tensor> bias,
                  const std::optional<Tensor> input_ids,
                  const std::optional<Tensor> tid2eid, const int64_t k_group,
                  const int64_t group_count, const int64_t group_select_mode,
                  const int64_t renorm, const int64_t norm_type,
                  const bool out_flag, const double routed_scaling_factor,
                  const double eps, Tensor weights, Tensor experts,
                  Tensor scratch) const override {
    if (weights.ndim() != 2 || k != static_cast<int64_t>(weights.size(1)) ||
        bias || input_ids || tid2eid || k_group != 1 || group_count != 1 ||
        (group_select_mode != 0 && group_select_mode != 1) ||
        (renorm != 0 && renorm != 1) || norm_type != 0 || out_flag ||
        routed_scaling_factor != 1.0 || eps != 1e-20)
      throw std::invalid_argument("unsupported NpuMoeGatingTopK configuration");
    (*this)(x, renorm != 0, weights, experts, scratch);
  }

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
           weights.size(1) <= logits.size(1) && experts.device() == device &&
           experts.dtype() == DataType::kInt32 &&
           experts.shape() == weights.shape() && experts.IsContiguous() &&
           scratch.device() == device &&
           scratch.dtype() == DataType::kFloat32 &&
           scratch.shape() == logits.shape() && scratch.IsContiguous();
  }

  Operator(const Tensor logits, bool renormalize, Tensor weights,
           Tensor experts, Tensor scratch)
      : NpuMoeGatingTopK(logits, renormalize, weights, experts, scratch),
        logits_(logits),
        weights_(weights),
        experts_(experts),
        scratch_(scratch),
        renormalize_(renormalize) {
    if (!supports(logits, renormalize, weights, experts, scratch)) {
      throw std::invalid_argument(
          "unsupported Ascend NpuMoeGatingTopK operands");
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
      throw std::invalid_argument("NpuMoeGatingTopK renormalization changed");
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
      ascend::CheckAcl(
          aclnnMoeGatingTopKGetWorkspaceSize(
              x, nullptr, weights.size(1), kOneGroup, kOneGroup,
              kSelectByGroupTopScores, renormalize_, kSoftmax,
              /*outFlag=*/false, /*routedScalingFactor=*/1.0, /*eps=*/1e-20,
              scores, ids, temp, &workspace_size_, &executor_),
          "NpuMoeGatingTopK workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "NpuMoeGatingTopK repeatable executor");
    } else {
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 0, x,
                                             const_cast<void*>(logits.data())),
                       "NpuMoeGatingTopK logits address update");
      ascend::CheckAcl(
          aclSetOutputTensorAddr(executor_, 0, scores, weights.data()),
          "NpuMoeGatingTopK weights address update");
      ascend::CheckAcl(
          aclSetOutputTensorAddr(executor_, 1, ids, experts.data()),
          "NpuMoeGatingTopK indices address update");
      ascend::CheckAcl(
          aclSetOutputTensorAddr(executor_, 2, temp, scratch.data()),
          "NpuMoeGatingTopK scratch address update");
    }
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size_,
                                                    "moe_gating_top_k");
    ascend::CheckAcl(
        aclnnMoeGatingTopK(arena.buf, workspace_size_, executor_, stream),
        "NpuMoeGatingTopK execution");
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
