#ifndef INFINI_OPS_ASCEND_MOEDISTRIBUTECOMBINE_KERNEL_H_
#define INFINI_OPS_ASCEND_MOEDISTRIBUTECOMBINE_KERNEL_H_

#include <stdexcept>

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_moe_distribute_combine_v2.h"
#include "base/moe_distribute_combine.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<MoeDistributeCombine, Device::Type::kAscend, 0>
    : public MoeDistributeCombine {
 public:
  Operator(const Tensor expanded,
           const Tensor experts,
           const Tensor assist,
           const Tensor ep_counts,
           const Tensor weights,
           const Tensor tp_counts,
           const Tensor mask,
           const Tensor scales,
           const std::string group, int64_t ep_size, int64_t ep_rank,
           int64_t expert_count,
           Tensor out)
      : MoeDistributeCombine(expanded, experts, assist, ep_counts, weights, tp_counts, mask, scales, group, ep_size, ep_rank, expert_count, out),
        expanded_(expanded),
        experts_(experts),
        assist_(assist),
        ep_counts_(ep_counts),
        weights_(weights),
        tp_counts_(tp_counts),
        mask_(mask),
        scales_(scales),
        out_(out),
        group_(group),
        ep_size_(ep_size),
        ep_rank_(ep_rank),
        expert_count_(expert_count) {
    const auto device = expanded.device();
    const auto dtype = expanded.dtype();
    if (group.empty() || ep_size < 2 || ep_rank < 0 || ep_rank >= ep_size ||
        expert_count <= 0 || expert_count % ep_size != 0 ||
        device.type() != Device::Type::kAscend ||
        (dtype != DataType::kBFloat16 && dtype != DataType::kFloat16) ||
        !Valid(expanded, device, dtype, 2) ||
        !Valid(experts, device, DataType::kInt32, 2) ||
        !Valid(assist, device, DataType::kInt32, 1) ||
        !Valid(ep_counts, device, DataType::kInt32, 1) ||
        !Valid(weights, device, DataType::kFloat32, 2) ||
        !Valid(tp_counts, device, DataType::kInt32, 1) ||
        !Valid(mask, device, DataType::kBool, 1) ||
        !Valid(scales, device, DataType::kFloat32, 1) ||
        !Valid(out, device, dtype, 2) ||
        mask.size(0) != experts.size(0) ||
        out.size(0) != experts.size(0) || out.size(1) != expanded.size(1) ||
        weights.shape() != experts.shape()) {
      throw std::invalid_argument("unsupported Ascend MoeDistributeCombine operands");
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive() || !executor_) return;
    expanded_.release();
    experts_.release();
    assist_.release();
    ep_counts_.release();
    weights_.release();
    tp_counts_.release();
    mask_.release();
    scales_.release();
    out_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor expanded,
           const Tensor experts,
           const Tensor assist,
           const Tensor ep_counts,
           const Tensor weights,
           const Tensor tp_counts,
           const Tensor mask,
           const Tensor scales,
           const std::string group, int64_t ep_size, int64_t ep_rank,
           int64_t expert_count,
           Tensor out) const override {
    if (group != group_ || ep_size != ep_size_ || ep_rank != ep_rank_ ||
        expert_count != expert_count_) {
      throw std::invalid_argument("MoeDistributeCombine communicator changed");
    }
    auto* expanded_desc = expanded_.get(const_cast<void*>(expanded.data()));
    auto* experts_desc = experts_.get(const_cast<void*>(experts.data()));
    auto* assist_desc = assist_.get(const_cast<void*>(assist.data()));
    auto* ep_counts_desc = ep_counts_.get(const_cast<void*>(ep_counts.data()));
    auto* weights_desc = weights_.get(const_cast<void*>(weights.data()));
    auto* tp_counts_desc = tp_counts_.get(const_cast<void*>(tp_counts.data()));
    auto* mask_desc = mask_.get(const_cast<void*>(mask.data()));
    auto* scales_desc = scales_.get(const_cast<void*>(scales.data()));
    auto* out_desc = out_.get(out.data());
    if (!executor_) {
      ascend::CheckAcl(aclnnMoeDistributeCombineV2GetWorkspaceSize(
          expanded_desc, experts_desc, assist_desc, ep_counts_desc, weights_desc,
          tp_counts_desc, mask_desc, nullptr, nullptr, nullptr, scales_desc,
          nullptr, group_.c_str(), ep_size_, ep_rank_, expert_count_,
          group_.c_str(), /*tpWorldSize=*/1, /*tpRankId=*/0,
          /*expertShardType=*/0, /*sharedExpertNum=*/0, /*sharedExpertRankNum=*/0,
          /*globalBs=*/0, /*outDtype=*/0, /*commQuantMode=*/0,
          /*groupListType=*/0, "", out_desc,
          &workspace_size_, &executor_), "MoeDistributeCombine workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "MoeDistributeCombine repeatable executor");
    } else {
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 0,
          expanded_desc, const_cast<void*>(expanded.data())), "MoeDistributeCombine expanded address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 1,
          experts_desc, const_cast<void*>(experts.data())), "MoeDistributeCombine experts address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 2,
          assist_desc, const_cast<void*>(assist.data())), "MoeDistributeCombine assist address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 3,
          ep_counts_desc, const_cast<void*>(ep_counts.data())), "MoeDistributeCombine ep_counts address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 4,
          weights_desc, const_cast<void*>(weights.data())), "MoeDistributeCombine weights address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 5,
          tp_counts_desc, const_cast<void*>(tp_counts.data())), "MoeDistributeCombine tp_counts address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 6,
          mask_desc, const_cast<void*>(mask.data())), "MoeDistributeCombine mask address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 10,
          scales_desc, const_cast<void*>(scales.data())), "MoeDistributeCombine scales address");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 0, out_desc,
          out.data()), "MoeDistributeCombine out address");
    }
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, workspace_size_, "moe_distribute_combine");
    ascend::CheckAcl(aclnnMoeDistributeCombineV2(arena.buf, workspace_size_, executor_,
                                        stream),
                     "MoeDistributeCombine execution");
  }

 private:
  static bool Valid(const Tensor tensor, const Device device, DataType dtype,
                    size_t dimensions) {
    return tensor.device() == device && tensor.dtype() == dtype &&
           tensor.ndim() == dimensions && tensor.IsContiguous();
  }

  mutable ascend::AclTensorCache expanded_;
  mutable ascend::AclTensorCache experts_;
  mutable ascend::AclTensorCache assist_;
  mutable ascend::AclTensorCache ep_counts_;
  mutable ascend::AclTensorCache weights_;
  mutable ascend::AclTensorCache tp_counts_;
  mutable ascend::AclTensorCache mask_;
  mutable ascend::AclTensorCache scales_;
  mutable ascend::AclTensorCache out_;
  std::string group_;
  int64_t ep_size_;
  int64_t ep_rank_;
  int64_t expert_count_;
  mutable uint64_t workspace_size_ = 0;
  mutable aclOpExecutor* executor_ = nullptr;
};

}  // namespace infini::ops

#endif
