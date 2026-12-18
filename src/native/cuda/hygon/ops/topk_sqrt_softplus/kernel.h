#pragma once
#include "base/topk_sqrt_softplus.h"
#include "native/cuda/hygon/ops/topk_sqrt_softplus/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<TopkSqrtSoftplus, Device::Type::kHygon>
    : public TopkSqrtSoftplus {
 public:
  using TopkSqrtSoftplus::TopkSqrtSoftplus;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor logits, const Tensor bias, bool normalize,
                  float multiplier, Tensor weights, Tensor ids) const override {
    if (!logits.numel()) return;
    auto run = [&](auto items) {
      sqrt_softplus::Route<128, decltype(items)::value>
          <<<logits.size(0), 128, 0, static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const float*>(logits.data()),
              static_cast<const float*>(bias.data()),
              static_cast<float*>(weights.data()),
              static_cast<int*>(ids.data()), logits.size(1), ids.size(1),
              normalize, multiplier);
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("TopkSqrtSoftplus launch failed");
    };
    if (logits.size(1) <= 128)
      run(std::integral_constant<int, 1>{});
    else if (logits.size(1) <= 512)
      run(std::integral_constant<int, 4>{});
    else if (logits.size(1) <= 2048)
      run(std::integral_constant<int, 16>{});
    else
      throw std::invalid_argument(
          "Hygon TopkSqrtSoftplus supports up to 2048 experts");
  }
};
}  // namespace infini::ops
