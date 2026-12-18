#pragma once
#include <climits>
#include <cmath>
#include <stdexcept>

#include "operator.h"
namespace infini::ops {
// Per-token manifold-constrained Hyper-Connections. Pack pre[S], post[S]
// and the residual mixing matrix [S,S] in input-stream major order.
class HcMix : public Operator<HcMix> {
 public:
  HcMix(const Tensor residual, const Tensor weight, const Tensor scale,
        const Tensor bias, float rms_eps, float eps, int64_t iterations,
        Tensor mixes) {
    if (residual.ndim() != 3 || residual.dtype() != DataType::kBFloat16 ||
        !residual.size(1) || residual.size(1) > INT_MAX || !residual.size(2) ||
        residual.size(2) > INT_MAX / residual.size(1) || !(rms_eps > 0) ||
        !std::isfinite(rms_eps) || !(eps > 0) || !std::isfinite(eps) ||
        iterations < 1 || iterations > INT_MAX)
      throw std::invalid_argument(
          "HcMix requires BF16 [T,S,D] and positive epsilons and iterations");
    auto n = residual.size(1);
    auto k = n * (n + 2);
    if (weight.ndim() != 2 || weight.size(0) != k ||
        weight.size(1) != n * residual.size(2) || bias.ndim() != 1 ||
        bias.size(0) != k || scale.ndim() != 1 || scale.size(0) != 3 ||
        mixes.ndim() != 2 || mixes.size(0) != residual.size(0) ||
        mixes.size(1) != k || !residual.IsContiguous())
      throw std::invalid_argument(
          "HcMix invalid projection or coefficient shape");
    for (const auto& t : {weight, scale, bias, mixes})
      if (t.dtype() != DataType::kFloat32 || !t.IsContiguous() ||
          t.device() != residual.device())
        throw std::invalid_argument(
            "HcMix requires contiguous FP32 parameters and outputs on one "
            "device");
  }
  virtual void operator()(const Tensor residual, const Tensor weight,
                          const Tensor scale, const Tensor bias, float rms_eps,
                          float eps, int64_t iterations,
                          Tensor mixes) const = 0;
};
}  // namespace infini::ops
