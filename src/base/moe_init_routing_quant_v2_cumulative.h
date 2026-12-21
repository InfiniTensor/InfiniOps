#ifndef INFINI_OPS_BASE_MOE_INIT_ROUTING_QUANT_V2_CUMULATIVE_H_
#define INFINI_OPS_BASE_MOE_INIT_ROUTING_QUANT_V2_CUMULATIVE_H_

#define INFINI_OPS_HAS_MOE_INIT_ROUTING_QUANT_V2_CUMULATIVE 1
#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class MoeInitRoutingQuantV2Cumulative
    : public Operator<MoeInitRoutingQuantV2Cumulative> {
 public:
  static constexpr bool kAutomaticDefault = true;

  // Expert output contains inclusive token counts across expert IDs.
  MoeInitRoutingQuantV2Cumulative(const Tensor x, const Tensor expert_idx,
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
