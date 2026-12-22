#pragma once

#include "base/causal_conv1d_silu.h"

namespace infini::ops {
template <>
class Operator<CausalConv1dSilu, Device::Type::kMoore> final
    : public CausalConv1dSilu {
 public:
  using CausalConv1dSilu::CausalConv1dSilu;

  static bool supports(const Tensor x, const Tensor weight,
                       const std::optional<Tensor> bias, Tensor state,
                       Tensor out);
  void operator()(const Tensor x, const Tensor weight,
                  const std::optional<Tensor> bias, Tensor state,
                  Tensor out) const override;
};
}  // namespace infini::ops
