#ifndef INFINI_OPS_BASE_MOE_INIT_ROUTING_V3_CUMULATIVE_H_
#define INFINI_OPS_BASE_MOE_INIT_ROUTING_V3_CUMULATIVE_H_

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class MoeInitRoutingV3Cumulative : public Operator<MoeInitRoutingV3Cumulative> {
 public:
  static constexpr bool kAutomaticDefault = true;

  // Expert output contains inclusive token counts across expert IDs.
  MoeInitRoutingV3Cumulative(const Tensor x, const Tensor expert_idx,
                             Tensor expanded_x, Tensor expanded_row_idx,
                             Tensor expert_tokens_count,
                             Tensor dynamic_quant_scale) {}

  virtual void operator()(const Tensor x, const Tensor expert_idx,
                          Tensor expanded_x, Tensor expanded_row_idx,
                          Tensor expert_tokens_count,
                          Tensor dynamic_quant_scale) const = 0;
};

}  // namespace infini::ops

#endif
