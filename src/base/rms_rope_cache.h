#pragma once

#include "operator.h"

namespace infini::ops {

// Normalize a KV row, rotate the interleaved suffix and update a paged cache.
// Preserve BF16 rounding between normalization and rotary embedding.
class RmsRopeCache : public Operator<RmsRopeCache> {
 public:
  RmsRopeCache(const Tensor input, const Tensor weight, const Tensor positions,
               const Tensor table, const Tensor slots, float eps,
               Tensor cache) {}
  virtual void operator()(const Tensor input, const Tensor weight,
                          const Tensor positions, const Tensor table,
                          const Tensor slots, float eps,
                          Tensor cache) const = 0;
};

}  // namespace infini::ops
