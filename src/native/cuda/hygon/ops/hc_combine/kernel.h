#pragma once
#include <algorithm>

#include "base/hc_combine.h"
#include "native/cuda/hygon/ops/hc_combine/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<HcCombine, Device::Type::kHygon> : public HcCombine {
 public:
  using HcCombine::HcCombine;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor residual, const Tensor mixes,
                  std::optional<Tensor> branch, Tensor out) const override {
    if (!residual.numel()) return;
    auto n = residual.size(0) * residual.size(2);
    auto blocks = std::min<size_t>(65535, 1 + (n - 1) / 256);
    auto launch = [&](auto s) {
      hc::Combine<decltype(s)::value>
          <<<blocks, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const __nv_bfloat16*>(residual.data()),
              static_cast<const float*>(mixes.data()),
              branch ? static_cast<const __nv_bfloat16*>(branch->data())
                     : nullptr,
              static_cast<__nv_bfloat16*>(out.data()), residual.size(2), n);
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("HcCombine launch failed");
    };
    if (residual.size(1) == 4)
      launch(std::integral_constant<int, 4>{});
    else if (residual.size(1) == 2)
      launch(std::integral_constant<int, 2>{});
    else
      throw std::invalid_argument("Hygon HcCombine requires 2 or 4 streams");
  }
};
}  // namespace infini::ops
