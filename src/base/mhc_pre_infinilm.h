#pragma once
#include "operator.h"

namespace infini::ops {
class MhcPreInfinilmSingleTokenBatchConfig final : public Config {
 public:
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<MhcPreInfinilmSingleTokenBatchConfig>(*this);
  }

  static bool Enabled(const Config* config) {
    return dynamic_cast<const MhcPreInfinilmSingleTokenBatchConfig*>(config) !=
           nullptr;
  }
};

class MhcPreInfinilm : public Operator<MhcPreInfinilm> {
 public:
  MhcPreInfinilm(const Tensor residual, const Tensor projection,
                 const Tensor scales, const Tensor bias, double norm_eps,
                 double mix_eps, int64_t iterations, Tensor collapsed,
                 Tensor post, Tensor combination) {}
  virtual void operator()(const Tensor residual, const Tensor projection,
                          const Tensor scales, const Tensor bias,
                          double norm_eps, double mix_eps, int64_t iterations,
                          Tensor collapsed, Tensor post,
                          Tensor combination) const = 0;
};

template <>
struct CacheKeyBuilder<MhcPreInfinilm> {
  template <typename... Args>
  detail::CacheKey operator()(const Config& config, const Args&... args) const {
    if (MhcPreInfinilmSingleTokenBatchConfig::Enabled(&config)) {
      return detail::CacheKey::Build(config.implementation_index(), true,
                                     args...);
    }
    return detail::CacheKey::Build(config.implementation_index(), args...);
  }
};
}  // namespace infini::ops
