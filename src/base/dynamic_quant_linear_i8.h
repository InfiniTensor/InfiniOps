#pragma once
#include "operator.h"

namespace infini::ops {
// Dynamic symmetric row quantization followed by per-output-channel W8A8
// linear projection. Weight is [N,K], scale is [N,1], output is [M,N].
// Quantization and scaling obey PerChannelQuantI8 followed by I8Gemm.
class DynamicQuantLinearI8 : public Operator<DynamicQuantLinearI8> {
 public:
  static constexpr bool kAutomaticDefault = true;
  DynamicQuantLinearI8(const Tensor x, const Tensor weight,
                       const Tensor weight_scale, Tensor out) {}
  virtual void operator()(const Tensor x, const Tensor weight,
                          const Tensor weight_scale, Tensor out) const = 0;
};
}  // namespace infini::ops
