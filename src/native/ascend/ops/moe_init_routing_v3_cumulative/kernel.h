#ifndef INFINI_OPS_ASCEND_MOE_INIT_ROUTING_V3_CUMULATIVE_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_INIT_ROUTING_V3_CUMULATIVE_KERNEL_H_

#include "base/moe_init_routing_v3_cumulative.h"
#include "native/ascend/ops/moe_init_routing_quant_v2/kernel.h"
#include "operator.h"

namespace infini::ops {

#if __has_include("aclnnop/aclnn_moe_init_routing_v3.h")
template <>
class Operator<MoeInitRoutingV3Cumulative, Device::Type::kAscend, 0>
    : public ascend::MoeInitRoutingQuantV2Kernel<MoeInitRoutingV3Cumulative, 0,
                                                 true> {
 public:
  using MoeInitRoutingQuantV2Kernel::MoeInitRoutingQuantV2Kernel;
};

#endif

}  // namespace infini::ops

#endif
