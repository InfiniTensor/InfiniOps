#ifndef INFINI_OPS_MOORE_GATE_UP_SWIGLU_KERNEL_H_
#define INFINI_OPS_MOORE_GATE_UP_SWIGLU_KERNEL_H_

#include "base/internal_gate_up_swiglu.h"

namespace infini::ops {

template <>
class Operator<internal::GateUpSwiglu, Device::Type::kMoore>
    : public internal::GateUpSwiglu {
 public:
  using GateUpSwiglu::GateUpSwiglu;

  static bool supports(const Tensor input, const Tensor weight, Tensor out);

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  Tensor out) const override;
};

template <>
struct CacheKeyBuilder<internal::GateUpSwiglu> {
  detail::CacheKey operator()(const Config& config, const Tensor input,
                              const Tensor weight, Tensor out) const {
    // Tensor metadata alone does not describe pointer alignment.
    const bool supported =
        Operator<internal::GateUpSwiglu, Device::Type::kMoore>::supports(
            input, weight, out);
    return detail::CacheKey::Build(config.implementation_index(), supported,
                                   input, weight, out);
  }
};

}  // namespace infini::ops

#endif
