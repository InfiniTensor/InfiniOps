#pragma once
#include "operator.h"
namespace infini::ops {
// For aligned triples, gather the last row accepted by greedy verification.
// Advance position and slot by one for a contiguous paged draft cache.
class SelectMtpRows : public Operator<SelectMtpRows> {
 public:
  SelectMtpRows(Tensor tokens, Tensor target, Tensor proposal, Tensor hidden,
                Tensor positions, Tensor slots, Tensor tables, Tensor ids,
                Tensor selected, Tensor pos, Tensor slot, Tensor blocks,
                Tensor lengths) {}
  virtual void operator()(Tensor tokens, Tensor target, Tensor proposal,
                          Tensor hidden, Tensor positions, Tensor slots,
                          Tensor tables, Tensor ids, Tensor selected,
                          Tensor pos, Tensor slot, Tensor blocks,
                          Tensor lengths) const = 0;
};
}  // namespace infini::ops
