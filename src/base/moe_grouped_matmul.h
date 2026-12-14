#ifndef INFINI_OPS_BASE_MOE_GROUPED_MATMUL_H_
#define INFINI_OPS_BASE_MOE_GROUPED_MATMUL_H_

#include "operator.h"

namespace infini::ops {

// Rows of input are grouped by expert. Weight is [experts, out, in] and
// group_counts is an int64 count per expert, including any empty groups.
class MoeGroupedMatmul : public Operator<MoeGroupedMatmul> {
 public:
  static constexpr bool kAutomaticDefault = true;

  MoeGroupedMatmul(const Tensor input, const Tensor weight,
                   const Tensor group_counts, Tensor out) {}

  virtual void operator()(const Tensor input, const Tensor weight,
                          const Tensor group_counts, Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
