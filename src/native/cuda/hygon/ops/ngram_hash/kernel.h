#pragma once
#include <algorithm>

#include "base/ngram_hash.h"
#include "native/cuda/hygon/ops/ngram_hash/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<NgramHash, Device::Type::kHygon> : public NgramHash {
 public:
  using NgramHash::NgramHash;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor tokens, const Tensor slots,
                  const Tensor positions, const Tensor vocab,
                  const Tensor multipliers, const Tensor primes,
                  const Tensor offsets, int64_t pad, Tensor history,
                  Tensor context, Tensor out) const override {
    auto stream = static_cast<cudaStream_t>(stream_);
    if (!tokens.numel()) return;
    auto grid = [](size_t n) {
      return std::min<size_t>((n + 255) / 256, 65535);
    };
    auto launch = [&](auto id) {
      ngram_hash::Context<<<grid(tokens.numel()), 256, 0, stream>>>(
          static_cast<const decltype(id)*>(tokens.data()),
          static_cast<const int*>(slots.data()),
          static_cast<const int*>(positions.data()),
          static_cast<const int*>(vocab.data()), vocab.numel(), pad,
          static_cast<const int*>(history.data()), history.size(0),
          static_cast<int*>(context.data()), tokens.numel(),
          multipliers.size(1));
    };
    if (tokens.dtype() == DataType::kInt32)
      launch(int32_t{});
    else
      launch(int64_t{});
    ngram_hash::Hash<<<grid(out.numel()), 256, 0, stream>>>(
        static_cast<const int*>(slots.data()),
        static_cast<const int*>(positions.data()),
        static_cast<const int*>(context.data()),
        static_cast<const int64_t*>(multipliers.data()),
        static_cast<const int64_t*>(primes.data()),
        static_cast<const int64_t*>(offsets.data()),
        static_cast<int*>(history.data()), static_cast<int64_t*>(out.data()),
        history.size(0), tokens.numel(), multipliers.size(1), primes.size(2),
        out.numel());
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("NgramHash launch failed");
  }
};
}  // namespace infini::ops
