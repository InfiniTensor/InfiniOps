#pragma once
#include <cuda_runtime.h>

#include <type_traits>

#include "base/moe_align_block_size.h"
#include "native/cuda/hygon/ops/moe_align_block_size/kernel.cuh"

namespace infini::ops {
template <>
class Operator<MoeAlignBlockSize, Device::Type::kHygon, 0>
    : public MoeAlignBlockSize {
 public:
  using MoeAlignBlockSize::MoeAlignBlockSize;
  using MoeAlignBlockSize::operator();
  bool capture_safe() const override { return true; }

 protected:
  void Run(const Tensor ids, const std::optional<Tensor> map, int64_t experts,
           int64_t tile, Tensor sorted, Tensor blocks,
           Tensor count) const override {
    if (experts <= 128 && numel_ <= 512) {
      auto launch = [&](auto capacity) {
        constexpr int n = decltype(capacity)::value;
        hygon_moe::AlignSparse<n>
            <<<1, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
                static_cast<const int*>(ids.data()),
                map ? static_cast<const int*>(map->data()) : nullptr,
                static_cast<int*>(sorted.data()),
                static_cast<int*>(blocks.data()),
                static_cast<int*>(count.data()), numel_, experts, tile,
                sorted_token_ids_size_, experts_ids_size_,
                map ? map->numel() : 0);
      };
      if (numel_ <= 256)
        launch(std::integral_constant<int, 256>{});
      else
        launch(std::integral_constant<int, 512>{});
    } else if (experts <= 128 && numel_ <= 65536) {
      constexpr int parts = 64;
      const size_t bytes = ((parts + 1) * experts + 1) * sizeof(int);
      hygon_moe::AlignRoutes<parts>
          <<<1, 256, bytes, static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const int*>(ids.data()),
              map ? static_cast<const int*>(map->data()) : nullptr,
              static_cast<int*>(sorted.data()),
              static_cast<int*>(blocks.data()), static_cast<int*>(count.data()),
              numel_, experts, tile, sorted_token_ids_size_, experts_ids_size_,
              map ? map->numel() : 0);
    } else {
      moe_align_block_size_detail::MoeAlignBlockSizeKernel<<<
          1, 256, experts * sizeof(int), static_cast<cudaStream_t>(stream_)>>>(
          static_cast<const int*>(ids.data()),
          map ? static_cast<const int*>(map->data()) : nullptr,
          static_cast<int*>(sorted.data()), static_cast<int*>(blocks.data()),
          static_cast<int*>(count.data()), numel_, experts, tile,
          sorted_token_ids_size_, experts_ids_size_, map ? map->numel() : 0);
    }
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Hygon MoE block alignment launch failed");
  }
};
}  // namespace infini::ops
