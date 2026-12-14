#ifndef INFINI_OPS_BASE_SCATTER_PAGED_KV_CACHE_H_
#define INFINI_OPS_BASE_SCATTER_PAGED_KV_CACHE_H_
#include "operator.h"
namespace infini::ops {
// Write a row to the slot assigned by the scheduler. Negative slots are
// skipped.
class ScatterPagedKvCache : public Operator<ScatterPagedKvCache> {
 public:
  ScatterPagedKvCache(const Tensor input, const Tensor slots, Tensor cache) {}
  virtual void operator()(const Tensor input, const Tensor slots,
                          Tensor cache) const = 0;
};
}  // namespace infini::ops
#endif
