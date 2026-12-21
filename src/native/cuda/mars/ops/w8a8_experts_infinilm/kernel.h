#pragma once
#include "base/moe_compute_common.h"
#include "base/w8a8_experts_infinilm.h"
namespace infini::ops {
template <>
class Operator<W8a8ExpertsInfinilm, Device::Type::kMars> final
    : public W8a8ExpertsInfinilm {
 public:
  Operator(const Tensor x, const Tensor weights, const Tensor ids,
           const Tensor up, const Tensor us, const Tensor down, const Tensor ds,
           double limit, std::optional<double> scale, Tensor out)
      : W8a8ExpertsInfinilm(x, weights, ids, up, us, down, ds, limit, scale,
                            out),
        metadata_{x, weights, ids, up, us, down, ds, out} {
    using namespace moe_detail;
    Require(x.ndim() == 2 && up.ndim() == 3 && down.ndim() == 3 &&
            ids.ndim() == 2 && weights.shape() == ids.shape() &&
            x.device().type() == Device::Type::kMars &&
            x.dtype() == DataType::kBFloat16 && out.dtype() == x.dtype() &&
            x.shape() == out.shape() && weights.dtype() == DataType::kFloat32 &&
            ids.dtype() == DataType::kInt32 && us.dtype() == weights.dtype() &&
            ds.dtype() == weights.dtype() && up.dtype() == DataType::kInt8 &&
            down.dtype() == DataType::kInt8 && scale && *scale == 1.0 &&
            limit == std::numeric_limits<float>::max());
    const size_t e = up.size(0), d = x.size(1), m = down.size(2);
    Require(e > 0 && e <= 1023 && d && m && d % 64 == 0 && m % 64 == 0 &&
            d <= 65536 && m <= 65536 && x.size(0) && ids.size(0) == x.size(0) &&
            ids.size(1) && ids.size(1) <= e &&
            up.shape() == Tensor::Shape{e, 2 * m, d} &&
            down.shape() == Tensor::Shape{e, d, m} &&
            us.shape() == Tensor::Shape{e, 2 * m, 1} &&
            ds.shape() == Tensor::Shape{e, d, 1});
    Bound(Product(ids.numel(), std::max(d, 2 * m)));
    Views({out, x, weights, ids, up, us, down, ds}, 1);
  }
  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override;
  void operator()(const Tensor x, const Tensor weights, const Tensor ids,
                  const Tensor up, const Tensor us, const Tensor down,
                  const Tensor ds, double limit,
                  const std::optional<double> scale, Tensor out) const override;

 private:
  std::vector<Tensor> metadata_;
};
}  // namespace infini::ops
