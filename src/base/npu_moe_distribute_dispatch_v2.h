#ifndef INFINI_OPS_BASE_NPU_MOE_DISTRIBUTE_DISPATCH_V2_H_
#define INFINI_OPS_BASE_NPU_MOE_DISTRIBUTE_DISPATCH_V2_H_

#include <string>

#include "operator.h"

namespace infini::ops {

// Unquantized, uniform-batch expert parallel communication on Ascend A3.
// The bool mask identifies valid rows in each rank's padded token slice.
class NpuMoeDistributeDispatchV2 : public Operator<NpuMoeDistributeDispatchV2> {
 public:
  static constexpr bool kAutomaticDefault = true;

  NpuMoeDistributeDispatchV2(const Tensor tokens, const Tensor experts,
                             const Tensor mask, const std::string group,
                             int64_t ep_size, int64_t ep_rank,
                             int64_t expert_count, Tensor expanded,
                             Tensor dynamic_scales, Tensor assist,
                             Tensor group_counts, Tensor ep_counts,
                             Tensor tp_counts, Tensor expanded_scales) {}

  NpuMoeDistributeDispatchV2(
      const Tensor x, const Tensor expert_ids, const std::string group_ep,
      const int64_t ep_world_size, const int64_t ep_rank_id,
      const int64_t moe_expert_num, const std::optional<Tensor> scales,
      const std::optional<Tensor> x_active_mask,
      const std::optional<Tensor> expert_scales,
      const std::optional<Tensor> elastic_info,
      const std::optional<Tensor> performance_info, const std::string group_tp,
      const int64_t tp_world_size, const int64_t tp_rank_id,
      const int64_t expert_shard_type, const int64_t shared_expert_num,
      const int64_t shared_expert_rank_num, const int64_t quant_mode,
      const int64_t global_bs, const int64_t expert_token_nums_type,
      const std::string comm_alg, const int64_t zero_expert_num,
      const int64_t copy_expert_num, const int64_t const_expert_num,
      const std::optional<int64_t> y_dtype,
      const std::optional<int64_t> x_dtype,
      const std::optional<int64_t> scales_dtype, Tensor expanded,
      Tensor dynamic_scales, Tensor assist, Tensor group_counts,
      Tensor ep_counts, Tensor tp_counts, Tensor expanded_scales) {}
  virtual void operator()(
      const Tensor x, const Tensor expert_ids, const std::string group_ep,
      const int64_t ep_world_size, const int64_t ep_rank_id,
      const int64_t moe_expert_num, const std::optional<Tensor> scales,
      const std::optional<Tensor> x_active_mask,
      const std::optional<Tensor> expert_scales,
      const std::optional<Tensor> elastic_info,
      const std::optional<Tensor> performance_info, const std::string group_tp,
      const int64_t tp_world_size, const int64_t tp_rank_id,
      const int64_t expert_shard_type, const int64_t shared_expert_num,
      const int64_t shared_expert_rank_num, const int64_t quant_mode,
      const int64_t global_bs, const int64_t expert_token_nums_type,
      const std::string comm_alg, const int64_t zero_expert_num,
      const int64_t copy_expert_num, const int64_t const_expert_num,
      const std::optional<int64_t> y_dtype,
      const std::optional<int64_t> x_dtype,
      const std::optional<int64_t> scales_dtype, Tensor expanded,
      Tensor dynamic_scales, Tensor assist, Tensor group_counts,
      Tensor ep_counts, Tensor tp_counts, Tensor expanded_scales) const = 0;

  virtual void operator()(const Tensor tokens, const Tensor experts,
                          const Tensor mask, const std::string group,
                          int64_t ep_size, int64_t ep_rank,
                          int64_t expert_count, Tensor expanded,
                          Tensor dynamic_scales, Tensor assist,
                          Tensor group_counts, Tensor ep_counts,
                          Tensor tp_counts, Tensor expanded_scales) const = 0;
};

}  // namespace infini::ops

#endif
