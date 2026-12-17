#ifndef INFINI_OPS_ASCEND_MOE_INIT_ROUTING_QUANT_V2_CUMULATIVE_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_INIT_ROUTING_QUANT_V2_CUMULATIVE_KERNEL_H_

#include "base/moe_init_routing_quant_v2_cumulative.h"
#include "native/ascend/ops/moe_init_routing_quant_v2/kernel.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<MoeInitRoutingQuantV2Cumulative, Device::Type::kAscend, 0>
    : public ascend::MoeInitRoutingQuantV2Kernel<
          MoeInitRoutingQuantV2Cumulative, 1> {
 public:
  using MoeInitRoutingQuantV2Kernel::MoeInitRoutingQuantV2Kernel;
};

}  // namespace infini::ops

#endif
