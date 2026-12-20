#ifndef INFINI_OPS_BASE_NPU_MOE_DISTRIBUTE_COMBINE_V2_H_
#define INFINI_OPS_BASE_NPU_MOE_DISTRIBUTE_COMBINE_V2_H_

#include <string>

#include "operator.h"

namespace infini::ops {

// Unquantized, uniform-batch expert parallel communication on Ascend A3.
// The bool mask identifies valid rows in each rank's padded token slice.
class NpuMoeDistributeCombineV2 : public Operator<NpuMoeDistributeCombineV2> {
 public:
  static constexpr bool kAutomaticDefault = true;

  NpuMoeDistributeCombineV2(const Tensor expanded, const Tensor experts,
                            const Tensor assist, const Tensor ep_counts,
                            const Tensor weights, const Tensor tp_counts,
                            const Tensor mask, const Tensor scales,
                            const std::string group, int64_t ep_size,
                            int64_t ep_rank, int64_t expert_count, Tensor out) {
  }

  NpuMoeDistributeCombineV2(
      const Tensor expand_x, const Tensor expert_ids,
      const Tensor assist_info_for_combine, const Tensor ep_send_counts,
      const Tensor expert_scales, const std::string group_ep,
      const int64_t ep_world_size, const int64_t ep_rank_id,
      const int64_t moe_expert_num, const std::optional<Tensor> tp_send_counts,
      const std::optional<Tensor> x_active_mask,
      const std::optional<Tensor> expand_scales,
      const std::optional<Tensor> shared_expert_x,
      const std::optional<Tensor> elastic_info,
      const std::optional<Tensor> ori_x,
      const std::optional<Tensor> const_expert_alpha_1,
      const std::optional<Tensor> const_expert_alpha_2,
      const std::optional<Tensor> const_expert_v,
      const std::optional<Tensor> performance_info, const std::string group_tp,
      const int64_t tp_world_size, const int64_t tp_rank_id,
      const int64_t expert_shard_type, const int64_t shared_expert_num,
      const int64_t shared_expert_rank_num, const int64_t global_bs,
      const int64_t comm_quant_mode, const std::string comm_alg,
      const int64_t zero_expert_num, const int64_t copy_expert_num,
      const int64_t const_expert_num, Tensor out) {}
  virtual void operator()(
      const Tensor expand_x, const Tensor expert_ids,
      const Tensor assist_info_for_combine, const Tensor ep_send_counts,
      const Tensor expert_scales, const std::string group_ep,
      const int64_t ep_world_size, const int64_t ep_rank_id,
      const int64_t moe_expert_num, const std::optional<Tensor> tp_send_counts,
      const std::optional<Tensor> x_active_mask,
      const std::optional<Tensor> expand_scales,
      const std::optional<Tensor> shared_expert_x,
      const std::optional<Tensor> elastic_info,
      const std::optional<Tensor> ori_x,
      const std::optional<Tensor> const_expert_alpha_1,
      const std::optional<Tensor> const_expert_alpha_2,
      const std::optional<Tensor> const_expert_v,
      const std::optional<Tensor> performance_info, const std::string group_tp,
      const int64_t tp_world_size, const int64_t tp_rank_id,
      const int64_t expert_shard_type, const int64_t shared_expert_num,
      const int64_t shared_expert_rank_num, const int64_t global_bs,
      const int64_t comm_quant_mode, const std::string comm_alg,
      const int64_t zero_expert_num, const int64_t copy_expert_num,
      const int64_t const_expert_num, Tensor out) const = 0;

  virtual void operator()(const Tensor expanded, const Tensor experts,
                          const Tensor assist, const Tensor ep_counts,
                          const Tensor weights, const Tensor tp_counts,
                          const Tensor mask, const Tensor scales,
                          const std::string group, int64_t ep_size,
                          int64_t ep_rank, int64_t expert_count,
                          Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
