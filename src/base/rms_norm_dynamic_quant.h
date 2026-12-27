#ifndef INFINI_OPS_BASE_RMS_NORM_DYNAMIC_QUANT_H_
#define INFINI_OPS_BASE_RMS_NORM_DYNAMIC_QUANT_H_

#include <cstdint>
#include <optional>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class RmsNormDynamicQuant : public Operator<RmsNormDynamicQuant> {
 public:
  static constexpr bool kAutomaticDefault = true;

  RmsNormDynamicQuant(const Tensor input, const Tensor gamma,
                      const std::optional<Tensor> smooth_scale,
                      const std::optional<Tensor> beta, double epsilon,
                      Tensor packed, Tensor scale) {}

  virtual void operator()(const Tensor input, const Tensor gamma,
                          const std::optional<Tensor> smooth_scale,
                          const std::optional<Tensor> beta, double epsilon,
                          Tensor packed, Tensor scale) const = 0;
};

}  // namespace infini::ops

#endif
