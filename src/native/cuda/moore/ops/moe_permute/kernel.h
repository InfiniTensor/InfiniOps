#pragma once
#include "base/moe_permute.h"

namespace infini::ops {
template <>
class Operator<MoePermute, Device::Type::kMoore> : public MoePermute {
 public:
  using MoePermute::MoePermute;
  using MoePermute::operator();
  bool capture_safe() const override { return true; }

  static bool supports(Tensor x, Tensor ids, std::optional<Tensor> map,
                       int64_t first, std::optional<Tensor> scores, Tensor out,
                       Tensor offsets, Tensor inv, std::optional<Tensor> idx,
                       std::optional<Tensor> weights) {
    const auto valid = [&](Tensor t, DataType dt) {
      return t.device() == out.device() &&
             t.device().type() == Device::Type::kMoore && t.dtype() == dt &&
             t.data() && t.IsContiguous() && t.numel() > 0;
    };
    return !map && !first && !scores && !idx && !weights &&
           valid(x, DataType::kBFloat16) && valid(out, x.dtype()) &&
           valid(ids, DataType::kInt32) && valid(offsets, ids.dtype()) &&
           valid(inv, ids.dtype()) && x.ndim() == 2 && ids.ndim() == 2 &&
           ids.size(0) == x.size(0) && ids.numel() <= 32768 &&
           offsets.ndim() == 1 && offsets.numel() >= 2 &&
           offsets.numel() <= 257 && inv.shape() == ids.shape() &&
           x.size(1) <= 16384 &&
           out.shape() == Tensor::Shape{ids.numel(), x.size(1)};
  }
  void operator()(Tensor x, Tensor ids, std::optional<Tensor> map,
                  int64_t first, std::optional<Tensor> scores, Tensor out,
                  Tensor offsets, Tensor inv, std::optional<Tensor> idx,
                  std::optional<Tensor> weights) const override;
};
}  // namespace infini::ops
