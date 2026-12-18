#pragma once
#include "base/gated_pair_pool.h"
#include "native/cuda/hygon/ops/gated_pair_pool/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"

namespace infini::ops {
template <>
class Operator<GatedPairPool, Device::Type::kHygon> : public GatedPairPool {
 public:
  using GatedPairPool::GatedPairPool;
  bool capture_safe() const override { return true; }

  void operator()(const Tensor values, const Tensor gates, const Tensor slots,
                  const Tensor positions, Tensor state,
                  Tensor out) const override {
    const int n = values.size(0);
    if (!n) return;
    const int width = values.size(1);
    const int threads = width <= 64 ? 64 : width <= 128 ? 128 : 256;
    auto stream = static_cast<cudaStream_t>(stream_);
    auto launch = [&](auto save) {
      gated_pair_pool::Run<decltype(save)::value><<<n, threads, 0, stream>>>(
          static_cast<const float*>(values.data()),
          static_cast<const float*>(gates.data()),
          static_cast<const int*>(slots.data()),
          static_cast<const int*>(positions.data()),
          static_cast<float*>(state.data()), static_cast<float*>(out.data()), n,
          width, state.size(0));
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("GatedPairPool launch failed");
    };
    launch(std::false_type{});
    launch(std::true_type{});
  }
};
}  // namespace infini::ops
