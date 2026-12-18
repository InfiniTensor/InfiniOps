#pragma once
#include "base/hc_mix.h"
#include "native/cuda/hygon/ops/hc_mix/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<HcMix, Device::Type::kHygon> : public HcMix {
 public:
  using HcMix::HcMix;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor residual, const Tensor weight,
                  const Tensor scale, const Tensor bias, float rms_eps,
                  float eps, int64_t iterations, Tensor mixes) const override {
    if (!residual.numel()) return;
    if (mixes.numel() > INT_MAX)
      throw std::invalid_argument("HcMix grid too large");
    auto stream = static_cast<cudaStream_t>(stream_);
    auto launch = [&](auto tag) {
      constexpr int s = decltype(tag)::value, threads = 256;
      auto data = static_cast<float*>(mixes.data());
      hc::Project<threads><<<mixes.numel(), threads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(residual.data()),
          static_cast<const float*>(weight.data()), data, residual.size(2) * s,
          mixes.size(1), rms_eps);
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("HcMix projection failed");
      hc::Sinkhorn<s>
          <<<(residual.size(0) * s * s + threads - 1) / threads, threads, 0,
             stream>>>(data, static_cast<const float*>(scale.data()),
                       static_cast<const float*>(bias.data()), eps, iterations,
                       residual.size(0));
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("HcMix normalization failed");
    };
    if (residual.size(1) == 4)
      launch(std::integral_constant<int, 4>{});
    else if (residual.size(1) == 2)
      launch(std::integral_constant<int, 2>{});
    else
      throw std::invalid_argument("Hygon HcMix requires 2 or 4 streams");
  }
};
}  // namespace infini::ops
