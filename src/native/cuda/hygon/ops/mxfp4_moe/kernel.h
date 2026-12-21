#pragma once
#include <algorithm>

#include "base/mxfp4_moe.h"
#include "native/cuda/hygon/ops/mxfp4_moe/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<Mxfp4Moe, Device::Type::kHygon> : public Mxfp4Moe {
 public:
  using Mxfp4Moe::Mxfp4Moe;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor x, const Tensor ids, const Tensor weights,
                  const Tensor packed, const Tensor scales,
                  std::optional<Tensor> shared, int64_t first, float limit,
                  Tensor scratch, Tensor out) const override {
    if (!x.numel()) return;
    using B = mxfp4_moe::B;
    mxfp4_moe::Experts e{
        static_cast<const uint8_t*>(packed.data()),
        static_cast<const uint8_t*>(scales.data()),
        shared ? static_cast<const B*>(shared->data()) : nullptr,
        static_cast<const int*>(ids.data()),
        static_cast<const float*>(weights.data()),
        int(first),
        int(packed.size(0)),
        int(ids.size(1)),
        int(x.size(1)),
        int(scratch.size(2))};
    auto stream = static_cast<cudaStream_t>(stream_);
    auto blocks = [](size_t n, size_t per) {
      return std::min<size_t>(65535, 1 + (n - 1) / per);
    };
    auto mid = static_cast<B*>(scratch.data());
    mxfp4_moe::GateUp<<<blocks(scratch.numel(), 8), 256, 0, stream>>>(
        e, static_cast<const B*>(x.data()), mid, scratch.numel(), limit);
    block_fake_quant::RoundBlocks<8>
        <<<blocks(scratch.numel(), 256), 256, 0, stream>>>(mid, mid,
                                                           scratch.numel());
    mxfp4_moe::Down<<<blocks(out.numel(), 8), 256, 0, stream>>>(
        e, mid, static_cast<float*>(out.data()), out.numel());
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Mxfp4Moe launch failed");
  }
};
}  // namespace infini::ops
