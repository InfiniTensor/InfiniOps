#ifndef INFINI_OPS_MOORE_BIAS_ROPE_AND_CACHE_KERNEL_H_
#define INFINI_OPS_MOORE_BIAS_ROPE_AND_CACHE_KERNEL_H_

#include "base/internal_bias_rope_and_cache.h"

namespace infini::ops {

template <>
class Operator<internal::BiasRopeAndCache, Device::Type::kMoore>
    : public internal::BiasRopeAndCache {
 public:
  using BiasRopeAndCache::BiasRopeAndCache;

  static bool supports(const Tensor accumulation, const Tensor bias,
                       const Tensor cosine, const Tensor sine,
                       const Tensor positions, const Tensor past_lengths,
                       const Tensor cache_rows, Tensor query, Tensor key_cache,
                       Tensor value_cache);

  bool capture_safe() const override { return true; }

  void operator()(const Tensor accumulation, const Tensor bias,
                  const Tensor cosine, const Tensor sine,
                  const Tensor positions, const Tensor past_lengths,
                  const Tensor cache_rows, Tensor query, Tensor key_cache,
                  Tensor value_cache) const override;
};

template <>
struct CacheKeyBuilder<internal::BiasRopeAndCache> {
  detail::CacheKey operator()(const Config& config, const Tensor accumulation,
                              const Tensor bias, const Tensor cosine,
                              const Tensor sine, const Tensor positions,
                              const Tensor past_lengths,
                              const Tensor cache_rows, Tensor query,
                              Tensor key_cache, Tensor value_cache) const {
    // Equal strides can describe separate views of different RoPE tables.
    const bool supported =
        Operator<internal::BiasRopeAndCache, Device::Type::kMoore>::supports(
            accumulation, bias, cosine, sine, positions, past_lengths,
            cache_rows, query, key_cache, value_cache);
    return detail::CacheKey::Build(config.implementation_index(), supported,
                                   accumulation, bias, cosine, sine, positions,
                                   past_lengths, cache_rows, query, key_cache,
                                   value_cache);
  }
};

}  // namespace infini::ops

#endif
