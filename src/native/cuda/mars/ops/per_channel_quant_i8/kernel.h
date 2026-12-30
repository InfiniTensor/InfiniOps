#pragma once
#include <climits>

#include "base/per_channel_quant_i8.h"
#include "native/cuda/mars/runtime_.h"
namespace infini::ops {
template <>
class Operator<PerChannelQuantI8, Device::Type::kMars> final
    : public PerChannelQuantI8 {
 public:
  using PerChannelQuantI8::PerChannelQuantI8;
  static bool supports(const Tensor x, Tensor packed, Tensor scale) {
    return x.device().type() == Device::Type::kMars &&
           x.device() == packed.device() && x.device() == scale.device() &&
           x.ndim() == 2 && x.shape() == packed.shape() && x.IsContiguous() &&
           packed.IsContiguous() && scale.IsContiguous() &&
           scale.shape() == Tensor::Shape{x.size(0), 1} && x.size(1) > 0 &&
           x.size(0) <= INT_MAX && x.size(1) % 8 == 0 &&
           packed.dtype() == DataType::kInt8 &&
           scale.dtype() == DataType::kFloat32 &&
           x.dtype() == DataType::kBFloat16;
  }
  bool capture_safe() const override { return true; }
  void operator()(const Tensor x, Tensor packed, Tensor scale) const override;
};
}  // namespace infini::ops
