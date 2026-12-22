#pragma once

#include "operator.h"

namespace infini::ops {

// Stable local expert ordering with unit smoothing. Only rows before
// offsets.back() are defined. Rejected pairs get a row map entry of -1.
class MoePermuteQuant : public Operator<MoePermuteQuant> {
 public:
  MoePermuteQuant(const Tensor input, const Tensor ids, const Tensor weights,
                  int64_t first_expert, Tensor packed, Tensor scales,
                  Tensor offsets, Tensor row_map, Tensor routed_weights) {}
  virtual void operator()(const Tensor input, const Tensor ids,
                          const Tensor weights, int64_t first_expert,
                          Tensor packed, Tensor scales, Tensor offsets,
                          Tensor row_map, Tensor routed_weights) const = 0;
};

}  // namespace infini::ops
