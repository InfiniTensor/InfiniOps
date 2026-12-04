#ifndef INFINI_OPS_CUDA_SUM_KERNEL_CUH_
#define INFINI_OPS_CUDA_SUM_KERNEL_CUH_

#include <cstddef>
#include <cstdint>

#include "native/cuda/kernel_commons.cuh"

namespace infini::ops::sum_detail {

struct Layout {
  std::int64_t shape[4]{};
  std::int64_t stride[4]{};
  std::int32_t rank{};
  std::int32_t axis{};
  std::int64_t reduce_length{};
};

template <Device::Type kDev, typename T, int kBlockSize>
__global__ void SumKernel(const T* input, T* out, Layout layout,
                          std::size_t output_count) {
  const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (auto pos =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       pos < output_count; pos += step) {
    auto remaining = pos;
    std::int64_t source = 0;
    for (int d = layout.rank - 1; d >= 0; --d) {
      if (d == layout.axis) continue;
      source += static_cast<std::int64_t>(remaining % layout.shape[d]) *
                layout.stride[d];
      remaining /= layout.shape[d];
    }
    float total = 0.0F;
    for (std::int64_t r = 0; r < layout.reduce_length; ++r) {
      total += Caster<kDev>::template Cast<float>(
          input[source + r * layout.stride[layout.axis]]);
    }
    out[pos] = Caster<kDev>::template Cast<T>(total);
  }
}

}  // namespace infini::ops::sum_detail

#endif  // INFINI_OPS_CUDA_SUM_KERNEL_CUH_
