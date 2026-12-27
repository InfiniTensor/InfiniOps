#pragma once
#include "operator.h"
namespace infini::ops {

// Dynamic W8A8 checkpoints can require BF16 input rounding. Keep this
// semantic choice out of implementation tuning and include it in the cache key.
class PerChannelQuantI8Config final : public Config {
 public:
  explicit PerChannelQuantI8Config(bool dynamic_bf16)
      : dynamic_bf16_(dynamic_bf16) {
    set_implementation_index(kAutomaticImplementation);
  }
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<PerChannelQuantI8Config>(*this);
  }
  bool requires_config_aware_provider() const override { return dynamic_bf16_; }
  static bool DynamicBf16From(const Config& config) {
    const auto* q = dynamic_cast<const PerChannelQuantI8Config*>(&config);
    return q && q->dynamic_bf16_;
  }

 private:
  bool dynamic_bf16_;
};

class PerChannelQuantI8 : public Operator<PerChannelQuantI8> {
 public:
  static constexpr bool kAutomaticDefault = true;
  PerChannelQuantI8(const Tensor x, Tensor packed, Tensor scale) {}
  virtual void operator()(const Tensor x, Tensor packed,
                          Tensor scale) const = 0;
};

template <>
struct CacheKeyBuilder<PerChannelQuantI8> {
  template <typename... Args>
  detail::CacheKey operator()(const Config& config, const Args&... args) const {
    return detail::CacheKey::Build(
        config.implementation_index(),
        PerChannelQuantI8Config::DynamicBf16From(config), args...);
  }
};

}  // namespace infini::ops
