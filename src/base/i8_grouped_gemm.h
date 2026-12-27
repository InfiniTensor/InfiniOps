#pragma once

#include "operator.h"

namespace infini::ops {

// Custom grouped W8A8 projection. Group e consumes rows [offsets[e],
// offsets[e+1]) of A[M,K] and W[e,N,K]. Scales are per row and output channel.
class I8GroupedGemm : public Operator<I8GroupedGemm> {
 public:
  static constexpr bool kAutomaticDefault = true;

  I8GroupedGemm(const Tensor a, const Tensor b, const Tensor a_scale,
                const Tensor b_scale, const std::vector<int64_t>& offsets,
                Tensor out) {}

  virtual void operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                          const Tensor b_scale,
                          const std::vector<int64_t>& offsets,
                          Tensor out) const = 0;
};

// Routing changes on every call. Providers consume offsets at execution time;
// only the tensor geometry determines the workspace and cached operator.
template <>
struct CacheKeyBuilder<I8GroupedGemm> {
  detail::CacheKey operator()(const Config& config, const Tensor a,
                              const Tensor b, const Tensor a_scale,
                              const Tensor b_scale,
                              const std::vector<int64_t>& offsets,
                              Tensor out) const {
    return detail::CacheKey::Build(config.implementation_index(), a, b, a_scale,
                                   b_scale, out);
  }
};

}  // namespace infini::ops
