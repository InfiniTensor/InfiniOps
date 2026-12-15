#ifndef INFINI_OPS_BASE_MOE_LOCAL_DISPATCH_H_
#define INFINI_OPS_BASE_MOE_LOCAL_DISPATCH_H_

#include "operator.h"

namespace infini::ops {

class MoeLocalDispatch : public Operator<MoeLocalDispatch> {
 public:
  static constexpr bool kAutomaticDefault = true;

  MoeLocalDispatch(const Tensor tokens, const Tensor ids, int64_t expert_count,
                   int64_t first_expert, Tensor expanded, Tensor indices,
                   Tensor counts) {}

  virtual void operator()(const Tensor tokens, const Tensor ids,
                          int64_t expert_count, int64_t first_expert,
                          Tensor expanded, Tensor indices,
                          Tensor counts) const = 0;
};

}  // namespace infini::ops

#endif
