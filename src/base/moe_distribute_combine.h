#ifndef INFINI_OPS_BASE_MOEDISTRIBUTECOMBINE_H_
#define INFINI_OPS_BASE_MOEDISTRIBUTECOMBINE_H_

#include <string>

#include "operator.h"

namespace infini::ops {

// Unquantized, uniform-batch expert parallel communication on Ascend A3.
// The bool mask identifies valid rows in each rank's padded token slice.
class MoeDistributeCombine : public Operator<MoeDistributeCombine> {
 public:
  static constexpr bool kAutomaticDefault = true;

  MoeDistributeCombine(const Tensor expanded,
           const Tensor experts,
           const Tensor assist,
           const Tensor ep_counts,
           const Tensor weights,
           const Tensor tp_counts,
           const Tensor mask,
           const Tensor scales,
           const std::string group, int64_t ep_size, int64_t ep_rank,
           int64_t expert_count,
           Tensor out) {}

  virtual void operator()(const Tensor expanded,
           const Tensor experts,
           const Tensor assist,
           const Tensor ep_counts,
           const Tensor weights,
           const Tensor tp_counts,
           const Tensor mask,
           const Tensor scales,
           const std::string group, int64_t ep_size, int64_t ep_rank,
           int64_t expert_count,
           Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
