#ifndef INFINI_OPS_BASE_INTERNAL_BIAS_ROPE_AND_CACHE_H_
#define INFINI_OPS_BASE_INTERNAL_BIAS_ROPE_AND_CACHE_H_

#include "operator.h"

namespace infini::ops::internal {

// Apply bias to packed QKV, rotate Q and K, and write K/V to the indexed cache.
// Positions must index the RoPE table, and cache rows and lengths must identify
// valid cache slots.
class BiasRopeAndCache : public Operator<BiasRopeAndCache> {
 public:
  BiasRopeAndCache(const Tensor accumulation, const Tensor bias,
                   const Tensor cosine, const Tensor sine,
                   const Tensor positions, const Tensor past_lengths,
                   const Tensor cache_rows, Tensor query, Tensor key_cache,
                   Tensor value_cache) {}

  virtual void operator()(const Tensor accumulation, const Tensor bias,
                          const Tensor cosine, const Tensor sine,
                          const Tensor positions, const Tensor past_lengths,
                          const Tensor cache_rows, Tensor query,
                          Tensor key_cache, Tensor value_cache) const = 0;
};

}  // namespace infini::ops::internal

#endif
