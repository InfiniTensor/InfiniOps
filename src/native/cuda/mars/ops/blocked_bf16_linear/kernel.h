#pragma once
#include "base/blocked_bf16_linear.h"
#include "native/cuda/mars/runtime_.h"
namespace infini::ops {
template <>
class Operator<BlockedBf16Linear, Device::Type::kMars> final
    : public BlockedBf16Linear {
 public:
  using BlockedBf16Linear::BlockedBf16Linear;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> residual,
                  const std::optional<Tensor> norm, const float eps,
                  Tensor out) const override;
};
}  // namespace infini::ops
