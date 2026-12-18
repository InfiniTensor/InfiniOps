#pragma once
#include <algorithm>

#include "base/pack_channel_int4.h"
#include "native/cuda/hygon/ops/pack_channel_int4/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"

namespace infini::ops {
template <>
class Operator<PackChannelInt4, Device::Type::kHygon> : public PackChannelInt4 {
 public:
  using PackChannelInt4::PackChannelInt4;
  void operator()(const Tensor weight, const Tensor scale, Tensor packed,
                  Tensor channel_scale) const override {
    if (weight.size(1) % 32 || weight.size(2) % 8 || weight.size(1) > INT_MAX)
      throw std::invalid_argument(
          "Hygon HIPC requires N divisible by 32 and K by 64");
    if (!weight.numel()) return;
    constexpr int threads = 256;
    auto blocks = std::min<size_t>(65535, 1 + (weight.numel() - 1) / threads);
    hipc_pack::Pack<threads>
        <<<blocks, threads, 0, static_cast<cudaStream_t>(stream_)>>>(
            static_cast<const uint32_t*>(weight.data()),
            static_cast<const __nv_bfloat16*>(scale.data()),
            static_cast<int8_t*>(packed.data()),
            static_cast<float*>(channel_scale.data()), weight.numel(),
            weight.size(1), weight.size(2));
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Hygon HIPC packing failed");
  }
};
}  // namespace infini::ops
