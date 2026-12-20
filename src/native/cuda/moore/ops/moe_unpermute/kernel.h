#pragma once
#include "base/moe_unpermute.h"

namespace infini::ops {
template <>
class Operator<MoeUnpermute, Device::Type::kMoore> : public MoeUnpermute {
 public:
  using MoeUnpermute::MoeUnpermute;
  using MoeUnpermute::operator();
  bool capture_safe() const override { return true; }

  static bool supports(Tensor x, std::optional<Tensor> scores, Tensor inv,
                       std::optional<Tensor> offsets, Tensor out) {
    const auto valid = [&](Tensor t, DataType dt) {
      return t.device() == out.device() &&
             t.device().type() == Device::Type::kMoore && t.dtype() == dt &&
             t.data() && t.IsContiguous() && t.numel() > 0;
    };
    return !offsets && scores && valid(*scores, DataType::kFloat32) &&
           valid(inv, DataType::kInt32) && valid(x, DataType::kBFloat16) &&
           valid(out, x.dtype()) && inv.ndim() == 2 &&
           scores->shape() == inv.shape() && x.ndim() == 2 &&
           x.size(0) == inv.numel() && inv.numel() <= 65535 &&
           x.size(1) <= 16384 &&
           out.shape() == Tensor::Shape{inv.size(0), x.size(1)};
  }
  void operator()(Tensor x, std::optional<Tensor> scores, Tensor inv,
                  std::optional<Tensor> offsets, Tensor out) const override;
};
}  // namespace infini::ops
