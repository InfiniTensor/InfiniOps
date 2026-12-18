#pragma once
#include "base/ring_exchange.h"
#include "native/cuda/hygon/ops/ring_exchange/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<RingExchange, Device::Type::kHygon> : public RingExchange {
 public:
  using RingExchange::RingExchange;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor history, const Tensor commits, Tensor ring,
                  Tensor staged) const override {
    if (!staged.numel()) return;
    if (ring.data() == staged.data())
      throw std::invalid_argument("ring and staging must not alias");
    auto stream = static_cast<cudaStream_t>(stream_);
    auto transfer = [&](auto tag) {
      using T = decltype(tag);
      const int width = ring.size(2) * sizeof(uint16_t) / sizeof(T);
      const int threads = width <= 64 ? 64 : width <= 128 ? 128 : 256;
      auto cache = static_cast<T*>(ring.data());
      auto scratch = static_cast<T*>(staged.data());
      if (history.numel()) {
        rolling_window::Transfer<false, T>
            <<<history.numel(), threads, 0, stream>>>(
                static_cast<const int*>(history.data()), cache, scratch,
                ring.size(0), width);
        if (cudaGetLastError() != cudaSuccess)
          throw std::runtime_error("RingExchange gather failed");
      }
      if (commits.numel()) {
        rolling_window::Transfer<true, T>
            <<<commits.numel(), threads, 0, stream>>>(
                static_cast<const int*>(commits.data()),
                scratch + history.numel() * width, cache, ring.size(0), width);
        if (cudaGetLastError() != cudaSuccess)
          throw std::runtime_error("RingExchange scatter failed");
      }
    };
    if (!(ring.size(2) % 8) &&
        !(reinterpret_cast<uintptr_t>(ring.data()) % 16) &&
        !(reinterpret_cast<uintptr_t>(staged.data()) % 16))
      transfer(uint4{});
    else
      transfer(uint16_t{});
  }
};
}  // namespace infini::ops
