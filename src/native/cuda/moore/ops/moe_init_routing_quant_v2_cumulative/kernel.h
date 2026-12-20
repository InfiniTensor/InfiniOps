#pragma once
#include "base/moe_init_routing_quant_v2_cumulative.h"
namespace infini::ops {
template <>
class Operator<MoeInitRoutingQuantV2Cumulative, Device::Type::kMoore>
    : public MoeInitRoutingQuantV2Cumulative {
 public:
  using MoeInitRoutingQuantV2Cumulative::MoeInitRoutingQuantV2Cumulative;
  bool capture_safe() const override { return true; }
  static bool supports(Tensor x, Tensor ids, Tensor packed, Tensor inv,
                       Tensor ends, Tensor scales) {
    const auto valid = [&](Tensor t, DataType dt) {
      return t.device() == x.device() &&
             t.device().type() == Device::Type::kMoore && t.dtype() == dt &&
             t.data() && t.IsContiguous() && t.numel() > 0;
    };
    return valid(x, DataType::kBFloat16) && valid(ids, DataType::kInt32) &&
           valid(packed, DataType::kInt8) && valid(inv, DataType::kInt32) &&
           valid(ends, DataType::kInt32) && valid(scales, DataType::kFloat32) &&
           x.ndim() == 2 && x.size(1) == 4096 && x.size(0) <= 4096 &&
           ids.shape() == Tensor::Shape{x.size(0), 8} &&
           packed.shape() == Tensor::Shape{ids.numel(), 4096} &&
           inv.shape() == Tensor::Shape{ids.numel()} &&
           ends.shape() == Tensor::Shape{128} &&
           scales.shape() == Tensor::Shape{ids.numel()} &&
           reinterpret_cast<uintptr_t>(x.data()) % 16 == 0 &&
           reinterpret_cast<uintptr_t>(packed.data()) % 8 == 0;
  }
  void operator()(Tensor x, Tensor ids, Tensor packed, Tensor inv, Tensor ends,
                  Tensor scales) const override;
};
}  // namespace infini::ops
