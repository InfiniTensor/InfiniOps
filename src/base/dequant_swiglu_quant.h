#ifndef INFINI_OPS_BASE_DEQUANT_SWIGLU_QUANT_H_
#define INFINI_OPS_BASE_DEQUANT_SWIGLU_QUANT_H_

#include <cstdint>
#include <optional>
#include <string>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class DequantSwigluQuant : public Operator<DequantSwigluQuant> {
 public:
  static constexpr bool kAutomaticDefault = true;

  DequantSwigluQuant(const Tensor x, const Tensor weight_scale,
                     const Tensor activation_scale,
                     const std::optional<Tensor> bias,
                     const std::optional<Tensor> quant_scale,
                     const std::optional<Tensor> quant_offset,
                     const Tensor group_index, bool activate_left,
                     std::string quant_mode, int64_t swiglu_mode,
                     double clamp_limit, Tensor out, Tensor out_scale) {}

  virtual void operator()(
      const Tensor x, const Tensor weight_scale, const Tensor activation_scale,
      const std::optional<Tensor> bias, const std::optional<Tensor> quant_scale,
      const std::optional<Tensor> quant_offset, const Tensor group_index,
      bool activate_left, std::string quant_mode, int64_t swiglu_mode,
      double clamp_limit, Tensor out, Tensor out_scale) const = 0;
};

}  // namespace infini::ops

#endif
