#ifndef INFINI_OPS_BASE_MOEDISTRIBUTEDISPATCH_H_
#define INFINI_OPS_BASE_MOEDISTRIBUTEDISPATCH_H_

#include <string>

#include "operator.h"

namespace infini::ops {

// Unquantized, uniform-batch expert parallel communication on Ascend A3.
// The bool mask identifies valid rows in each rank's padded token slice.
class MoeDistributeDispatch : public Operator<MoeDistributeDispatch> {
 public:
  static constexpr bool kAutomaticDefault = true;

  MoeDistributeDispatch(const Tensor tokens,
           const Tensor experts,
           const Tensor mask,
           const std::string group, int64_t ep_size, int64_t ep_rank,
           int64_t expert_count,
           Tensor expanded,
           Tensor dynamic_scales,
           Tensor assist,
           Tensor group_counts,
           Tensor ep_counts,
           Tensor tp_counts,
           Tensor scales) {}

  virtual void operator()(const Tensor tokens,
           const Tensor experts,
           const Tensor mask,
           const std::string group, int64_t ep_size, int64_t ep_rank,
           int64_t expert_count,
           Tensor expanded,
           Tensor dynamic_scales,
           Tensor assist,
           Tensor group_counts,
           Tensor ep_counts,
           Tensor tp_counts,
           Tensor scales) const = 0;
};

}  // namespace infini::ops

#endif
