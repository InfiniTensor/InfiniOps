#pragma once

#include <infini/ops/runtime.h>
#include <type_traits>
#include <cstdint>
#include <limits>

namespace infini::ops::cuda_style {

// Preserve full-width shape and stride values. Larger ranks use the original
// device descriptor. Launch parameters never refer to the host-side Plan.
template <unsigned Views> struct PointwiseLayout {
  static constexpr unsigned capacity = 4;
  Tensor::Size shape[capacity]{};
  Tensor::Stride strides[Views][capacity]{};

  // The quotient is shared by all views. Physical offsets stay full width.
  __device__ void offsets(Tensor::Size i, Tensor::Size rank, Tensor::Size (&result)[Views]) const {
#pragma unroll
    for (unsigned d = capacity - 1; d > 0; --d) {
      if (d >= rank) continue;
      const auto width = static_cast<std::uint32_t>(shape[d]);
      const auto coord = static_cast<std::uint32_t>(i) % width;
      i = static_cast<std::uint32_t>(i) / width;
#pragma unroll
      for (unsigned v = 0; v < Views; ++v) result[v] += coord * strides[v][d];
    }
#pragma unroll
    for (unsigned v = 0; v < Views; ++v) result[v] += i * strides[v][0];
  }

  static bool fits(const Tensor &out) {
    return out.ndim() <= capacity && out.numel() <= std::numeric_limits<std::uint32_t>::max();
  }

  void assign(const Tensor &out, const Tensor *input = nullptr) {
    for (Tensor::Size i = 0; i < out.ndim(); ++i) {
      shape[i] = out.size(i);
      strides[0][i] = out.stride(i);
      if constexpr (Views == 2) strides[1][i] = input->stride(i);
    }
  }
};
static_assert(std::is_trivially_copyable_v<PointwiseLayout<2>> &&
              sizeof(PointwiseLayout<2>) <= 128);

} // namespace infini::ops::cuda_style
