#ifndef INFINI_OPS_BASE_NPU_GROUPED_MATMUL_H_
#define INFINI_OPS_BASE_NPU_GROUPED_MATMUL_H_

#include "operator.h"

namespace infini::ops {

// Rows of input are grouped by expert. Weight is [experts, out, in] and
// group_counts is an int64 count per expert, including any empty groups.
class NpuGroupedMatmul : public Operator<NpuGroupedMatmul> {
 public:
  static constexpr bool kAutomaticDefault = true;

  NpuGroupedMatmul(const Tensor input, const Tensor packed_weight,
                   const Tensor group_counts, Tensor out) {}

  NpuGroupedMatmul(const std::vector<Tensor> x,
                   const std::vector<Tensor> weight,
                   const std::vector<Tensor> bias,
                   const std::vector<Tensor> scale,
                   const std::vector<Tensor> offset,
                   const std::vector<Tensor> antiquant_scale,
                   const std::vector<Tensor> antiquant_offset,
                   const std::vector<Tensor> per_token_scale,
                   const std::optional<Tensor> group_list,
                   const std::vector<Tensor> activation_input,
                   const std::vector<Tensor> activation_quant_scale,
                   const std::vector<Tensor> activation_quant_offset,
                   const std::optional<int64_t> split_item,
                   const std::optional<int64_t> group_type,
                   const std::optional<int64_t> group_list_type,
                   const std::optional<int64_t> act_type,
                   const std::optional<std::vector<int64_t>> tuning_config,
                   const std::optional<int64_t> output_dtype,
                   const std::optional<int64_t> x_dtype,
                   const std::optional<int64_t> weight_dtype,
                   const std::optional<int64_t> scale_dtype,
                   const std::optional<int64_t> per_token_scale_dtype,
                   Tensor out) {}
  virtual void operator()(
      const std::vector<Tensor> x, const std::vector<Tensor> weight,
      const std::vector<Tensor> bias, const std::vector<Tensor> scale,
      const std::vector<Tensor> offset,
      const std::vector<Tensor> antiquant_scale,
      const std::vector<Tensor> antiquant_offset,
      const std::vector<Tensor> per_token_scale,
      const std::optional<Tensor> group_list,
      const std::vector<Tensor> activation_input,
      const std::vector<Tensor> activation_quant_scale,
      const std::vector<Tensor> activation_quant_offset,
      const std::optional<int64_t> split_item,
      const std::optional<int64_t> group_type,
      const std::optional<int64_t> group_list_type,
      const std::optional<int64_t> act_type,
      const std::optional<std::vector<int64_t>> tuning_config,
      const std::optional<int64_t> output_dtype,
      const std::optional<int64_t> x_dtype,
      const std::optional<int64_t> weight_dtype,
      const std::optional<int64_t> scale_dtype,
      const std::optional<int64_t> per_token_scale_dtype, Tensor out) const = 0;

  virtual void operator()(const Tensor input, const Tensor packed_weight,
                          const Tensor group_counts, Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
