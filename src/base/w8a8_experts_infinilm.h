#ifndef INFINI_OPS_BASE_W8A8_EXPERTS_INFINILM_H_
#define INFINI_OPS_BASE_W8A8_EXPERTS_INFINILM_H_

#include "operator.h"

namespace infini::ops {

// Private TP epilogue. UnitShared requires a single constant (ID 0,
// weight 1) route. AddRouted consumes the initialized shared contribution
// in out and accumulates the rounded routed contribution in-place.
class DeepseekV4ExpertEpilogue final : public Config {
 public:
  enum Mode { UnitShared, AddRouted };
  explicit DeepseekV4ExpertEpilogue(Mode value) : mode(value) {}
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<DeepseekV4ExpertEpilogue>(*this);
  }
  bool requires_config_aware_provider() const override { return true; }
  const Mode mode;
};

// Reference W8A8 path: channelwise weights and per-row symmetric activation
// quantization and INT32 dot products. Routed experts round each weighted
// contribution to the activation dtype before FP32 reduction and scaling.
// A null routed_scale selects the shared-expert activation and epilogue.
// Weight tensors are rank-local. TP reduction is the caller's responsibility.
class W8a8ExpertsInfinilm : public Operator<W8a8ExpertsInfinilm> {
 public:
  W8a8ExpertsInfinilm(const Tensor x, const Tensor weights,
                      const Tensor indices, const Tensor gate_up,
                      const Tensor gate_up_scale, const Tensor down,
                      const Tensor down_scale, double swiglu_limit,
                      const std::optional<double> routed_scale, Tensor out) {
    (void)x;
    (void)weights;
    (void)indices;
    (void)gate_up;
    (void)gate_up_scale;
    (void)down;
    (void)down_scale;
    (void)swiglu_limit;
    (void)routed_scale;
    (void)out;
  }

  virtual void operator()(const Tensor x, const Tensor weights,
                          const Tensor indices, const Tensor gate_up,
                          const Tensor gate_up_scale, const Tensor down,
                          const Tensor down_scale, double swiglu_limit,
                          const std::optional<double> routed_scale,
                          Tensor out) const = 0;
};

template <>
struct CacheKeyBuilder<W8a8ExpertsInfinilm> {
  template <typename... Args>
  detail::CacheKey operator()(const Config& config, const Args&... args) const {
    auto* ep = dynamic_cast<const DeepseekV4ExpertEpilogue*>(&config);
    return detail::CacheKey::Build(config.implementation_index(),
                                   ep ? 1 + int(ep->mode) : 0, args...);
  }
};

}  // namespace infini::ops

#endif
