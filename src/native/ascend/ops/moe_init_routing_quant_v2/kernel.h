#ifndef INFINI_OPS_ASCEND_MOE_INIT_ROUTING_QUANT_V2_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_INIT_ROUTING_QUANT_V2_KERNEL_H_

#include <memory>
#include <stdexcept>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_moe_init_routing_quant_v2.h"
#if __has_include("aclnnop/aclnn_moe_init_routing_v3.h")
#include "aclnnop/aclnn_moe_init_routing_v3.h"
#endif
#include "base/moe_init_routing_quant_v2.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

namespace ascend {

template <typename RoutingOp, int64_t ExpertTokensMode, bool UseV3 = false>
class MoeInitRoutingQuantV2Kernel : public RoutingOp {
 public:
  static bool supports(const Tensor x, const Tensor expert_idx,
                       Tensor expanded_x, Tensor expanded_row_idx,
                       Tensor expert_tokens_count, Tensor dynamic_quant_scale) {
    return x.device().type() == Device::Type::kAscend &&
           x.dtype() == DataType::kBFloat16 && x.ndim() == 2 &&
           x.IsContiguous() && expert_idx.device() == x.device() &&
           expert_idx.dtype() == DataType::kInt32 && expert_idx.ndim() == 2 &&
           expert_idx.IsContiguous() && expanded_x.device() == x.device() &&
           expanded_x.dtype() == DataType::kInt8 && expanded_x.IsContiguous() &&
           expanded_row_idx.device() == x.device() &&
           expanded_row_idx.dtype() == DataType::kInt32 &&
           expanded_row_idx.IsContiguous() &&
           expert_tokens_count.device() == x.device() &&
           expert_tokens_count.dtype() ==
               (UseV3 ? DataType::kInt64 : DataType::kInt32) &&
           expert_tokens_count.IsContiguous() &&
           dynamic_quant_scale.device() == x.device() &&
           dynamic_quant_scale.dtype() == DataType::kFloat32 &&
           dynamic_quant_scale.IsContiguous();
  }

  MoeInitRoutingQuantV2Kernel(const Tensor x, const Tensor expert_idx,
                              Tensor expanded_x, Tensor expanded_row_idx,
                              Tensor expert_tokens_count,
                              Tensor dynamic_quant_scale)
      : RoutingOp(x, expert_idx, expanded_x, expanded_row_idx,
                  expert_tokens_count, dynamic_quant_scale),
        expanded_x_cache_(expanded_x),
        expanded_row_idx_cache_(expanded_row_idx),
        expert_tokens_count_cache_(expert_tokens_count),
        dynamic_quant_scale_cache_(dynamic_quant_scale),
        x_cache_(x),
        expert_idx_cache_(expert_idx) {
    if (!supports(x, expert_idx, expanded_x, expanded_row_idx,
                  expert_tokens_count, dynamic_quant_scale)) {
      throw std::invalid_argument(
          "unsupported Ascend MoeInitRoutingQuantV2 operands");
    }
    t_expanded_x_ = expanded_x_cache_.get(expanded_x.data());
    t_expanded_row_idx_ = expanded_row_idx_cache_.get(expanded_row_idx.data());
    t_expert_tokens_count_ =
        expert_tokens_count_cache_.get(expert_tokens_count.data());
    t_dynamic_quant_scale_ =
        dynamic_quant_scale_cache_.get(dynamic_quant_scale.data());
    t_x_ = x_cache_.get(const_cast<void*>(x.data()));
    t_expert_idx_ = expert_idx_cache_.get(const_cast<void*>(expert_idx.data()));
    const int64_t active_num = static_cast<int64_t>(expanded_x.shape()[0]);
    const int64_t expert_num =
        static_cast<int64_t>(expert_tokens_count.shape()[0]);
#if __has_include("aclnnop/aclnn_moe_init_routing_v3.h")
    if constexpr (UseV3) {
      const int64_t expert_range[] = {0, expert_num};
      expert_range_.reset(aclCreateIntArray(expert_range, 2));
      if (!expert_range_) {
        throw std::runtime_error(
            "MoeInitRoutingV3 expert range allocation failed");
      }
      ascend::CheckAcl(
          aclnnMoeInitRoutingV3GetWorkspaceSize(
              t_x_, t_expert_idx_, nullptr, nullptr, active_num, 0, expert_num,
              0, ExpertTokensMode, true, 1, expert_range_.get(),
              /*rowIdxType=*/0, t_expanded_x_, t_expanded_row_idx_,
              t_expert_tokens_count_, t_dynamic_quant_scale_, &workspace_size_,
              &executor_),
          "MoeInitRoutingV3 workspace query");
    } else
#endif
    {
      ascend::CheckAcl(
          aclnnMoeInitRoutingQuantV2GetWorkspaceSize(
              t_x_, t_expert_idx_, nullptr, nullptr, active_num, 0, expert_num,
              0, ExpertTokensMode, true, 1, t_expanded_x_, t_expanded_row_idx_,
              t_expert_tokens_count_, nullptr, t_dynamic_quant_scale_,
              &workspace_size_, &executor_),
          "MoeInitRoutingQuantV2 workspace query");
    }
    ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                     "MoeInitRoutingQuantV2 repeatable executor");
  }

  ~MoeInitRoutingQuantV2Kernel() {
    if (!ascend::IsAclRuntimeAlive()) {
      expert_range_.release();
      return;
    }
    expanded_x_cache_.release();
    expanded_row_idx_cache_.release();
    expert_tokens_count_cache_.release();
    dynamic_quant_scale_cache_.release();
    x_cache_.release();
    expert_idx_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor x, const Tensor expert_idx, Tensor expanded_x,
                  Tensor expanded_row_idx, Tensor expert_tokens_count,
                  Tensor dynamic_quant_scale) const override {
    auto* t_expanded_x = expanded_x_cache_.get(expanded_x.data());
    auto* t_expanded_row_idx =
        expanded_row_idx_cache_.get(expanded_row_idx.data());
    auto* t_expert_tokens_count =
        expert_tokens_count_cache_.get(expert_tokens_count.data());
    auto* t_dynamic_quant_scale =
        dynamic_quant_scale_cache_.get(dynamic_quant_scale.data());
    auto* t_x = x_cache_.get(const_cast<void*>(x.data()));
    auto* t_expert_idx =
        expert_idx_cache_.get(const_cast<void*>(expert_idx.data()));
    ascend::CheckAcl(
        aclSetInputTensorAddr(executor_, 0, t_x, const_cast<void*>(x.data())),
        "MoeInitRoutingQuantV2 x address update");
    ascend::CheckAcl(
        aclSetInputTensorAddr(executor_, 1, t_expert_idx,
                              const_cast<void*>(expert_idx.data())),
        "MoeInitRoutingQuantV2 ids address update");
    ascend::CheckAcl(
        aclSetOutputTensorAddr(executor_, 0, t_expanded_x, expanded_x.data()),
        "MoeInitRoutingQuantV2 x output address update");
    ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 1, t_expanded_row_idx,
                                            expanded_row_idx.data()),
                     "MoeInitRoutingQuantV2 row address update");
    ascend::CheckAcl(aclSetOutputTensorAddr(executor_, 2, t_expert_tokens_count,
                                            expert_tokens_count.data()),
                     "MoeInitRoutingQuantV2 count address update");
    ascend::CheckAcl(
        aclSetOutputTensorAddr(executor_, UseV3 ? 3 : 4, t_dynamic_quant_scale,
                               dynamic_quant_scale.data()),
        "MoeInitRoutingQuantV2 scale address update");
    auto stream = static_cast<aclrtStream>(this->stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, workspace_size_, "moe_init_routing_quant_v2");
#if __has_include("aclnnop/aclnn_moe_init_routing_v3.h")
    if constexpr (UseV3) {
      ascend::CheckAcl(
          aclnnMoeInitRoutingV3(arena.buf, workspace_size_, executor_, stream),
          "MoeInitRoutingV3 execution");
    } else
#endif
    {
      ascend::CheckAcl(aclnnMoeInitRoutingQuantV2(arena.buf, workspace_size_,
                                                  executor_, stream),
                       "MoeInitRoutingQuantV2 execution");
    }
  }

 private:
  mutable ascend::AclTensorCache expanded_x_cache_;

  mutable ascend::AclTensorCache expanded_row_idx_cache_;

  mutable ascend::AclTensorCache expert_tokens_count_cache_;

  mutable ascend::AclTensorCache dynamic_quant_scale_cache_;

  mutable ascend::AclTensorCache x_cache_;

  mutable ascend::AclTensorCache expert_idx_cache_;

  aclTensor* t_expanded_x_{nullptr};

  aclTensor* t_expanded_row_idx_{nullptr};

  aclTensor* t_expert_tokens_count_{nullptr};

  aclTensor* t_dynamic_quant_scale_{nullptr};

  aclTensor* t_x_{nullptr};

  aclTensor* t_expert_idx_{nullptr};

  struct IntArrayDeleter {
    void operator()(aclIntArray* array) const { aclDestroyIntArray(array); }
  };

  std::unique_ptr<aclIntArray, IntArrayDeleter> expert_range_;

  mutable aclOpExecutor* executor_{nullptr};

  uint64_t workspace_size_{0};
};

}  // namespace ascend

template <>
class Operator<MoeInitRoutingQuantV2, Device::Type::kAscend, 0>
    : public ascend::MoeInitRoutingQuantV2Kernel<MoeInitRoutingQuantV2, 2> {
 public:
  using MoeInitRoutingQuantV2Kernel::MoeInitRoutingQuantV2Kernel;
};

}  // namespace infini::ops

#endif
