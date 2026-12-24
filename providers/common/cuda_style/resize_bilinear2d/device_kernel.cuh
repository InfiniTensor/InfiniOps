// Derived from the fixed InfiniOps device kernel at 1ca4777610d77e9063fffdb975ab35da8466104d.
// The provider supplies target storage types and uses its own runtime to launch.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace infini::ops::resize_bilinear2d_detail {

struct Layout {
  std::size_t channels;
  std::size_t input_height;
  std::size_t input_width;
  std::size_t output_height;
  std::size_t output_width;
  std::size_t input_strides[4];
  float scale_height;
  float scale_width;
  bool align_corners;
};

__device__ inline std::size_t Clamp(std::int64_t value, std::size_t maximum) {
  if (value < 0) return 0;
  const auto positive = static_cast<std::size_t>(value);
  return positive > maximum ? maximum : positive;
}

template <typename T>
__global__ void UpsampleBilinear2dKernel(const T* input, T* out, Layout layout,
                                         std::size_t output_count) {
  const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (auto pos =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       pos < output_count; pos += step) {
    auto remainder = pos;
    const auto w = remainder % layout.output_width;
    remainder /= layout.output_width;
    const auto h = remainder % layout.output_height;
    remainder /= layout.output_height;
    const auto c = remainder % layout.channels;
    const auto n = remainder / layout.channels;

    const float source_h =
        layout.align_corners
            ? static_cast<float>(h) * layout.scale_height
            : (static_cast<float>(h) + 0.5F) * layout.scale_height - 0.5F;
    const float source_w =
        layout.align_corners
            ? static_cast<float>(w) * layout.scale_width
            : (static_cast<float>(w) + 0.5F) * layout.scale_width - 0.5F;
    const auto h0_raw = static_cast<std::int64_t>(floorf(source_h));
    const auto w0_raw = static_cast<std::int64_t>(floorf(source_w));
    const float h1_weight = source_h - static_cast<float>(h0_raw);
    const float w1_weight = source_w - static_cast<float>(w0_raw);
    const auto h0 = Clamp(h0_raw, layout.input_height - 1);
    const auto h1 = Clamp(h0_raw + 1, layout.input_height - 1);
    const auto w0 = Clamp(w0_raw, layout.input_width - 1);
    const auto w1 = Clamp(w0_raw + 1, layout.input_width - 1);
    const auto base = n * layout.input_strides[0] + c * layout.input_strides[1];
    const float top_left = static_cast<float>(input[base + h0 * layout.input_strides[2] +
                                    w0 * layout.input_strides[3]]);
    const float top_right = static_cast<float>(input[base + h0 * layout.input_strides[2] +
                                    w1 * layout.input_strides[3]]);
    const float bottom_left = static_cast<float>(input[base + h1 * layout.input_strides[2] +
                                    w0 * layout.input_strides[3]]);
    const float bottom_right = static_cast<float>(input[base + h1 * layout.input_strides[2] +
                                    w1 * layout.input_strides[3]]);
    const float top = (1.0F - w1_weight) * top_left + w1_weight * top_right;
    const float bottom = (1.0F - w1_weight) * bottom_left + w1_weight * bottom_right;
    out[pos] = static_cast<T>((1.0F - h1_weight) * top + h1_weight * bottom);
  }
}

}  // namespace infini::ops::resize_bilinear2d_detail
