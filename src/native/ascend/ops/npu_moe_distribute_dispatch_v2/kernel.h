#ifndef INFINI_OPS_ASCEND_NPU_MOE_DISTRIBUTE_DISPATCH_V2_KERNEL_H_
#define INFINI_OPS_ASCEND_NPU_MOE_DISTRIBUTE_DISPATCH_V2_KERNEL_H_

#include <algorithm>
#include <stdexcept>

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_moe_distribute_dispatch_v2.h"
#include "base/npu_moe_distribute_dispatch_v2.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<NpuMoeDistributeDispatchV2, Device::Type::kAscend, 0>
    : public NpuMoeDistributeDispatchV2 {
 public:
  static Tensor Required(const std::optional<Tensor>& t) {
    if (!t)
      throw std::invalid_argument("missing required Ascend dispatch tensor");
    return *t;
  }
  Operator(const Tensor x, const Tensor expert_ids, const std::string group_ep,
           const int64_t ep_world_size, const int64_t ep_rank_id,
           const int64_t moe_expert_num, const std::optional<Tensor> scales,
           const std::optional<Tensor> x_active_mask,
           const std::optional<Tensor> expert_scales,
           const std::optional<Tensor> elastic_info,
           const std::optional<Tensor> performance_info,
           const std::string group_tp, const int64_t tp_world_size,
           const int64_t tp_rank_id, const int64_t expert_shard_type,
           const int64_t shared_expert_num,
           const int64_t shared_expert_rank_num, const int64_t quant_mode,
           const int64_t global_bs, const int64_t expert_token_nums_type,
           const std::string comm_alg, const int64_t zero_expert_num,
           const int64_t copy_expert_num, const int64_t const_expert_num,
           const std::optional<int64_t> y_dtype,
           const std::optional<int64_t> x_dtype,
           const std::optional<int64_t> scales_dtype, Tensor expanded,
           Tensor dynamic_scales, Tensor assist, Tensor group_counts,
           Tensor ep_counts, Tensor tp_counts, Tensor expanded_scales)
      : Operator(x, expert_ids, Required(x_active_mask), group_ep,
                 ep_world_size, ep_rank_id, moe_expert_num, expanded,
                 dynamic_scales, assist, group_counts, ep_counts, tp_counts,
                 expanded_scales) {
    if (group_tp != group_ep || tp_world_size != 1 || tp_rank_id != 0 ||
        expert_shard_type != 0 || shared_expert_num != 0 ||
        shared_expert_rank_num != 0 || global_bs != 0 || !comm_alg.empty() ||
        zero_expert_num || copy_expert_num || const_expert_num ||
        elastic_info || performance_info || scales || expert_scales ||
        quant_mode || expert_token_nums_type != 1 || y_dtype || x_dtype ||
        scales_dtype)
      throw std::invalid_argument(
          "unsupported NpuMoeDistributeDispatchV2 configuration");
  }
  void operator()(const Tensor x, const Tensor expert_ids,
                  const std::string group_ep, const int64_t ep_world_size,
                  const int64_t ep_rank_id, const int64_t moe_expert_num,
                  const std::optional<Tensor> scales,
                  const std::optional<Tensor> x_active_mask,
                  const std::optional<Tensor> expert_scales,
                  const std::optional<Tensor> elastic_info,
                  const std::optional<Tensor> performance_info,
                  const std::string group_tp, const int64_t tp_world_size,
                  const int64_t tp_rank_id, const int64_t expert_shard_type,
                  const int64_t shared_expert_num,
                  const int64_t shared_expert_rank_num,
                  const int64_t quant_mode, const int64_t global_bs,
                  const int64_t expert_token_nums_type,
                  const std::string comm_alg, const int64_t zero_expert_num,
                  const int64_t copy_expert_num, const int64_t const_expert_num,
                  const std::optional<int64_t> y_dtype,
                  const std::optional<int64_t> x_dtype,
                  const std::optional<int64_t> scales_dtype, Tensor expanded,
                  Tensor dynamic_scales, Tensor assist, Tensor group_counts,
                  Tensor ep_counts, Tensor tp_counts,
                  Tensor expanded_scales) const override {
    if (group_tp != group_ep || tp_world_size != 1 || tp_rank_id != 0 ||
        expert_shard_type != 0 || shared_expert_num != 0 ||
        shared_expert_rank_num != 0 || global_bs != 0 || !comm_alg.empty() ||
        zero_expert_num || copy_expert_num || const_expert_num ||
        elastic_info || performance_info || scales || expert_scales ||
        quant_mode || expert_token_nums_type != 1 || y_dtype || x_dtype ||
        scales_dtype)
      throw std::invalid_argument(
          "unsupported NpuMoeDistributeDispatchV2 configuration");
    (*this)(x, expert_ids, Required(x_active_mask), group_ep, ep_world_size,
            ep_rank_id, moe_expert_num, expanded, dynamic_scales, assist,
            group_counts, ep_counts, tp_counts, expanded_scales);
  }

  Operator(const Tensor tokens, const Tensor experts, const Tensor mask,
           const std::string group, int64_t ep_size, int64_t ep_rank,
           int64_t expert_count, Tensor expanded, Tensor dynamic_scales,
           Tensor assist, Tensor group_counts, Tensor ep_counts,
           Tensor tp_counts, Tensor scales)
      : NpuMoeDistributeDispatchV2(tokens, experts, mask, group, ep_size,
                                   ep_rank, expert_count, expanded,
                                   dynamic_scales, assist, group_counts,
                                   ep_counts, tp_counts, scales),
        tokens_(tokens),
        experts_(experts),
        mask_(mask),
        expanded_(expanded),
        dynamic_scales_(dynamic_scales),
        assist_(assist),
        group_counts_(group_counts),
        ep_counts_(ep_counts),
        tp_counts_(tp_counts),
        scales_(scales),
        group_(group),
        ep_size_(ep_size),
        ep_rank_(ep_rank),
        expert_count_(expert_count) {
    const auto device = tokens.device();
    const auto dtype = tokens.dtype();
    if (group.empty() || ep_size < 2 || ep_rank < 0 || ep_rank >= ep_size ||
        expert_count <= 0 || expert_count % ep_size != 0 ||
        device.type() != Device::Type::kAscend ||
        (dtype != DataType::kBFloat16 && dtype != DataType::kFloat16) ||
        !Valid(tokens, device, dtype, 2) ||
        !Valid(experts, device, DataType::kInt32, 2) ||
        !Valid(mask, device, DataType::kBool, 1) ||
        !Valid(expanded, device, dtype, 2) ||
        !Valid(dynamic_scales, device, DataType::kFloat32, 1) ||
        !Valid(assist, device, DataType::kInt32, 1) ||
        !Valid(group_counts, device, DataType::kInt64, 1) ||
        !Valid(ep_counts, device, DataType::kInt32, 1) ||
        !Valid(tp_counts, device, DataType::kInt32, 1) ||
        !Valid(scales, device, DataType::kFloat32, 1) ||
        mask.size(0) != experts.size(0) || experts.size(0) == 0 ||
        experts.size(1) == 0 || expanded.size(1) == 0 ||
        expanded.size(0) / static_cast<size_t>(ep_size) / experts.size(0) !=
            std::min(experts.size(1),
                     static_cast<size_t>(expert_count / ep_size)) ||
        expanded.size(0) % ep_size ||
        (expanded.size(0) / ep_size) % experts.size(0) ||
        assist.size(0) / 128 < expanded.size(0) ||
        scales.size(0) < expanded.size(0) ||
        ep_counts.size(0) < static_cast<size_t>(expert_count) ||
        tp_counts.size(0) < 1 || tokens.size(0) != experts.size(0) ||
        dynamic_scales.size(0) < expanded.size(0) ||
        tokens.size(1) != expanded.size(1) ||
        group_counts.size(0) != static_cast<size_t>(expert_count / ep_size)) {
      throw std::invalid_argument(
          "unsupported Ascend NpuMoeDistributeDispatchV2 operands");
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive() || !executor_) return;
    tokens_.release();
    experts_.release();
    mask_.release();
    expanded_.release();
    dynamic_scales_.release();
    assist_.release();
    group_counts_.release();
    ep_counts_.release();
    tp_counts_.release();
    scales_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor tokens, const Tensor experts, const Tensor mask,
                  const std::string group, int64_t ep_size, int64_t ep_rank,
                  int64_t expert_count, Tensor expanded, Tensor dynamic_scales,
                  Tensor assist, Tensor group_counts, Tensor ep_counts,
                  Tensor tp_counts, Tensor scales) const override {
    if (group != group_ || ep_size != ep_size_ || ep_rank != ep_rank_ ||
        expert_count != expert_count_) {
      throw std::invalid_argument(
          "NpuMoeDistributeDispatchV2 communicator changed");
    }
    auto* tokens_desc = tokens_.get(const_cast<void*>(tokens.data()));
    auto* experts_desc = experts_.get(const_cast<void*>(experts.data()));
    auto* mask_desc = mask_.get(const_cast<void*>(mask.data()));
    auto* expanded_desc = expanded_.get(expanded.data());
    auto* dynamic_scales_desc = dynamic_scales_.get(dynamic_scales.data());
    auto* assist_desc = assist_.get(assist.data());
    auto* group_counts_desc = group_counts_.get(group_counts.data());
    auto* ep_counts_desc = ep_counts_.get(ep_counts.data());
    auto* tp_counts_desc = tp_counts_.get(tp_counts.data());
    auto* scales_desc = scales_.get(scales.data());
    if (!executor_) {
      ascend::CheckAcl(
          aclnnMoeDistributeDispatchV2GetWorkspaceSize(
              tokens_desc, experts_desc, nullptr, mask_desc, nullptr,
              group_.c_str(), ep_size_, ep_rank_, expert_count_, group_.c_str(),
              /*tpWorldSize=*/1, /*tpRankId=*/0,
              /*expertShardType=*/0, /*sharedExpertNum=*/0,
              /*sharedExpertRankNum=*/0,
              /*quantMode=*/0, /*globalBs=*/0, /*expertTokenNumsType=*/1, "",
              expanded_desc, dynamic_scales_desc, assist_desc,
              group_counts_desc, ep_counts_desc, tp_counts_desc, scales_desc,
              &workspace_size_, &executor_),
          "NpuMoeDistributeDispatchV2 workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "NpuMoeDistributeDispatchV2 repeatable executor");
    } else {
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 0, tokens_desc,
                                             const_cast<void*>(tokens.data())),
                       "NpuMoeDistributeDispatchV2 tokens address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 1, experts_desc,
                                             const_cast<void*>(experts.data())),
                       "NpuMoeDistributeDispatchV2 experts address");
      ascend::CheckAcl(aclSetInputTensorAddr(executor_, 3, mask_desc,
                                             const_cast<void*>(mask.data())),
                       "NpuMoeDistributeDispatchV2 mask address");
      ascend::CheckAcl(
          aclSetOutputTensorAddr(executor_, 0, expanded_desc, expanded.data()),
          "NpuMoeDistributeDispatchV2 expanded address");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 1, dynamic_scales_desc,
                                              dynamic_scales.data()),
                       "NpuMoeDistributeDispatchV2 dynamic_scales address");
      ascend::CheckAcl(
          aclSetOutputTensorAddr(executor_, 2, assist_desc, assist.data()),
          "NpuMoeDistributeDispatchV2 assist address");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 3, group_counts_desc,
                                              group_counts.data()),
                       "NpuMoeDistributeDispatchV2 group_counts address");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 4, ep_counts_desc,
                                              ep_counts.data()),
                       "NpuMoeDistributeDispatchV2 ep_counts address");
      ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 5, tp_counts_desc,
                                              tp_counts.data()),
                       "NpuMoeDistributeDispatchV2 tp_counts address");
      ascend::CheckAcl(
          aclSetOutputTensorAddr(executor_, 6, scales_desc, scales.data()),
          "NpuMoeDistributeDispatchV2 scales address");
    }
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size_,
                                                    "moe_distribute_dispatch");
    ascend::CheckAcl(aclnnMoeDistributeDispatchV2(arena.buf, workspace_size_,
                                                  executor_, stream),
                     "NpuMoeDistributeDispatchV2 execution");
  }

 private:
  static bool Valid(const Tensor tensor, const Device device, DataType dtype,
                    size_t dimensions) {
    return tensor.device() == device && tensor.dtype() == dtype &&
           tensor.ndim() == dimensions && tensor.IsContiguous();
  }

  mutable ascend::AclTensorCache tokens_;
  mutable ascend::AclTensorCache experts_;
  mutable ascend::AclTensorCache mask_;
  mutable ascend::AclTensorCache expanded_;
  mutable ascend::AclTensorCache dynamic_scales_;
  mutable ascend::AclTensorCache assist_;
  mutable ascend::AclTensorCache group_counts_;
  mutable ascend::AclTensorCache ep_counts_;
  mutable ascend::AclTensorCache tp_counts_;
  mutable ascend::AclTensorCache scales_;
  std::string group_;
  int64_t ep_size_;
  int64_t ep_rank_;
  int64_t expert_count_;
  mutable uint64_t workspace_size_ = 0;
  mutable aclOpExecutor* executor_ = nullptr;
};

}  // namespace infini::ops

#endif
