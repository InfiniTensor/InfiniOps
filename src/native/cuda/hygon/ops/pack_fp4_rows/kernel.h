#pragma once
#include <algorithm>

#include "base/pack_fp4_rows.h"
#include "native/cuda/hygon/ops/pack_fp4_rows/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<PackFp4Rows, Device::Type::kHygon> : public PackFp4Rows {
 public:
  using PackFp4Rows::PackFp4Rows;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor rows, const Tensor ids, int64_t block_size,
                  Tensor packed) const override {
    if (!rows.numel()) return;
    auto launch = [&](auto size) {
      constexpr int group = decltype(size)::value;
      auto grid = std::min<size_t>(65535, 1 + (rows.numel() - 1) / 256);
      fp4_rows::Pack<group>
          <<<grid, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const __nv_bfloat16*>(rows.data()),
              static_cast<const int*>(ids.data()),
              static_cast<uint8_t*>(packed.data()), rows.numel(), rows.size(1),
              packed.size(0));
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("PackFp4Rows launch failed");
    };
    if (block_size == 16)
      launch(std::integral_constant<int, 16>{});
    else
      launch(std::integral_constant<int, 32>{});
  }
};
}  // namespace infini::ops
