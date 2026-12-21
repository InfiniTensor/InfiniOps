#pragma once
#include <algorithm>

#include "base/block_fake_quant.h"
#include "native/cuda/hygon/ops/block_fake_quant/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"

namespace infini::ops {
template <>
class Operator<BlockFakeQuant, Device::Type::kHygon> : public BlockFakeQuant {
 public:
  using BlockFakeQuant::BlockFakeQuant;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor x, int64_t bits, Tensor out) const override {
    if (!x.numel()) return;
    auto launch = [&](auto tag) {
      constexpr int width = decltype(tag)::value;
      auto grid = std::min<size_t>(65535, 1 + (x.numel() - 1) / 256);
      block_fake_quant::RoundBlocks<width>
          <<<grid, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const __nv_bfloat16*>(x.data()),
              static_cast<__nv_bfloat16*>(out.data()), x.numel());
    };
    if (bits == 8)
      launch(std::integral_constant<int, 8>{});
    else
      launch(std::integral_constant<int, 4>{});
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("BlockFakeQuant launch failed.");
  }
};
}  // namespace infini::ops
