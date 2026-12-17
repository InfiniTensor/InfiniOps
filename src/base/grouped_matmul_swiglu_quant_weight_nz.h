#ifndef INFINI_OPS_BASE_GROUPED_MATMUL_SWIGLU_QUANT_WEIGHT_NZ_H_
#define INFINI_OPS_BASE_GROUPED_MATMUL_SWIGLU_QUANT_WEIGHT_NZ_H_

#include <optional>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class GroupedMatmulSwigluQuantWeightNz
    : public Operator<GroupedMatmulSwigluQuantWeightNz> {
 public:
  static constexpr bool kAutomaticDefault = true;

  GroupedMatmulSwigluQuantWeightNz(
      const Tensor x, const Tensor weight, const Tensor weight_scale,
      const Tensor activation_scale, const Tensor group_ends,
      const std::optional<Tensor> bias, const std::optional<Tensor> offset,
      double swiglu_limit, Tensor output, Tensor output_scale,
      std::optional<Tensor> output_offset) {}

  virtual void operator()(
      const Tensor x, const Tensor weight, const Tensor weight_scale,
      const Tensor activation_scale, const Tensor group_ends,
      const std::optional<Tensor> bias, const std::optional<Tensor> offset,
      double swiglu_limit, Tensor output, Tensor output_scale,
      std::optional<Tensor> output_offset) const = 0;
};

}  // namespace infini::ops

#endif
