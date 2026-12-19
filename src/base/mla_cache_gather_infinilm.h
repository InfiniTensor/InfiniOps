#ifndef INFINI_OPS_BASE_MLA_CACHE_GATHER_INFINILM_H_
#define INFINI_OPS_BASE_MLA_CACHE_GATHER_INFINILM_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// Gather MODEL1 physical slots from U8 cache[pages,stride] into BF16
// out[T,512]. Page layout matches MlaCacheStoreInfinilm; invalid slots produce
// zero rows.
class MlaCacheGatherInfinilm : public Operator<MlaCacheGatherInfinilm> {
 public:
  MlaCacheGatherInfinilm(const Tensor cache, const Tensor slots,
                         const int64_t page_size, Tensor out) {
    assert(slots.ndim() == 1);
    assert((out.shape() == Tensor::Shape{slots.size(0), 512}));
    assert(page_size > 0 && cache.ndim() == 2);
    assert(cache.size(1) >= page_size * 584 && cache.stride(0) % 8 == 0);
    assert(cache.device() == out.device() && slots.device() == out.device());
  }
  virtual void operator()(const Tensor cache, const Tensor slots,
                          const int64_t page_size, Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
