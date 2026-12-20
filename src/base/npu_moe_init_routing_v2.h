#ifndef INFINI_OPS_BASE_NPU_MOE_INIT_ROUTING_V2_H_
#define INFINI_OPS_BASE_NPU_MOE_INIT_ROUTING_V2_H_

#include "operator.h"

namespace infini::ops {

class NpuMoeInitRoutingV2 : public Operator<NpuMoeInitRoutingV2> {
 public:
  static constexpr bool kAutomaticDefault = true;

  NpuMoeInitRoutingV2(const Tensor tokens, const Tensor ids,
                      int64_t expert_count, int64_t first_expert,
                      Tensor expanded, Tensor indices, Tensor counts) {}

  NpuMoeInitRoutingV2(
      const Tensor x, const Tensor expert_idx,
      const std::optional<Tensor> scale, const std::optional<Tensor> offset,
      const int64_t active_num, const int64_t expert_capacity,
      const int64_t expert_num, const int64_t drop_pad_mode,
      const int64_t expert_tokens_num_type, const bool expert_tokens_num_flag,
      const int64_t quant_mode, const std::vector<int64_t> active_expert_range,
      const int64_t row_idx_type, const std::optional<int64_t> x_dtype,
      Tensor expanded, Tensor indices, Tensor counts, Tensor expanded_scale) {}
  virtual void operator()(
      const Tensor x, const Tensor expert_idx,
      const std::optional<Tensor> scale, const std::optional<Tensor> offset,
      const int64_t active_num, const int64_t expert_capacity,
      const int64_t expert_num, const int64_t drop_pad_mode,
      const int64_t expert_tokens_num_type, const bool expert_tokens_num_flag,
      const int64_t quant_mode, const std::vector<int64_t> active_expert_range,
      const int64_t row_idx_type, const std::optional<int64_t> x_dtype,
      Tensor expanded, Tensor indices, Tensor counts,
      Tensor expanded_scale) const = 0;

  virtual void operator()(const Tensor tokens, const Tensor ids,
                          int64_t expert_count, int64_t first_expert,
                          Tensor expanded, Tensor indices,
                          Tensor counts) const = 0;
};

}  // namespace infini::ops

#endif
