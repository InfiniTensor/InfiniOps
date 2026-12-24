#ifndef INFINI_OPS_MARS_UPSAMPLE_BILINEAR2D_KERNEL_H_
#define INFINI_OPS_MARS_UPSAMPLE_BILINEAR2D_KERNEL_H_

#include <hcr/hc_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/upsample_bilinear2d.h"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {
namespace mars_upsample_bilinear2d_detail {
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
inline void Launch(const void* input, void* out, DataType dtype, Layout layout,
            std::size_t output_count, hcStream_t stream);
}  // namespace mars_upsample_bilinear2d_detail

template <>
class Operator<UpsampleBilinear2d, Device::Type::kMars, 0>
    : public UpsampleBilinear2d {
 public:
  static bool supports(const Tensor input,
                       const std::vector<std::int64_t> output_size,
                       const bool align_corners,
                       const std::optional<double> scales_h,
                       const std::optional<double> scales_w, Tensor out) {
    return Supports(input, output_size, align_corners, scales_h, scales_w, out,
                    false);
  }

 private:
  static bool Supports(const Tensor input,
                       const std::vector<std::int64_t> output_size,
                       const bool align_corners,
                       const std::optional<double> scales_h,
                       const std::optional<double> scales_w, Tensor out,
                       bool invocation) {
    (void)align_corners;
    if (input.device().type() != Device::Type::kMars ||
        input.device() != out.device() || input.shape().size() != 4 ||
        out.shape().size() != 4 || input.strides().size() != 4 ||
        out.strides().size() != 4 || output_size.size() != 2 ||
        output_size[0] <= 0 || output_size[1] <= 0 || scales_h || scales_w ||
        input.dtype() != out.dtype() ||
        (input.dtype() != DataType::kFloat16 &&
         input.dtype() != DataType::kBFloat16 &&
         input.dtype() != DataType::kFloat32) ||
        input.shape()[0] != out.shape()[0] ||
        input.shape()[1] != out.shape()[1])
      return false;
    const auto max_spatial =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    if (static_cast<std::uint64_t>(output_size[0]) > max_spatial ||
        static_cast<std::uint64_t>(output_size[1]) > max_spatial ||
        out.shape()[2] != static_cast<std::size_t>(output_size[0]) ||
        out.shape()[3] != static_cast<std::size_t>(output_size[1]) ||
        input.shape()[2] > max_spatial || input.shape()[3] > max_spatial)
      return false;

    std::size_t input_span = 1;
    std::size_t output_count = 1;
    for (std::size_t d = 0; d < 4; ++d) {
      const auto extent = input.shape()[d];
      const auto stride = input.strides()[d];
      if (!extent || !out.shape()[d] || stride < 0 ||
          static_cast<std::uint64_t>(stride) >
              static_cast<std::uint64_t>(
                  std::numeric_limits<std::int64_t>::max()) ||
          extent > static_cast<std::size_t>(
                       std::numeric_limits<std::int64_t>::max()) ||
          out.shape()[d] > static_cast<std::size_t>(
                               std::numeric_limits<std::int64_t>::max()) ||
          (extent - 1 > (std::numeric_limits<std::size_t>::max() - input_span) /
                            static_cast<std::size_t>(stride ? stride : 1)) ||
          output_count >
              std::numeric_limits<std::size_t>::max() / out.shape()[d])
        return false;
      input_span += (extent - 1) * static_cast<std::size_t>(stride);
      output_count *= out.shape()[d];
    }
    const auto width = input.element_size();
    if (!width ||
        input_span > std::numeric_limits<std::size_t>::max() / width ||
        output_count > std::numeric_limits<std::size_t>::max() / width ||
        !CheckedContiguous(out))
      return false;
    if (!invocation) return true;
    int current_device = -1;
    if (hcGetDevice(&current_device) != hcSuccess ||
        current_device != input.device().index() || !input.data() ||
        !out.data() || reinterpret_cast<std::uintptr_t>(input.data()) % width ||
        reinterpret_cast<std::uintptr_t>(out.data()) % width)
      return false;
    return !Overlaps(input.data(), input_span * width, out.data(),
                     output_count * width);
  }

 public:
  Operator(const Tensor input, const std::vector<std::int64_t> output_size,
           const bool align_corners, const std::optional<double> scales_h,
           const std::optional<double> scales_w, Tensor out)
      : UpsampleBilinear2d(input, output_size, align_corners, scales_h,
                           scales_w, out) {
    Validate(input, output_size, align_corners, scales_h, scales_w, out);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input,
                  const std::vector<std::int64_t> output_size,
                  const bool align_corners,
                  const std::optional<double> scales_h,
                  const std::optional<double> scales_w,
                  Tensor out) const override {
    if (input.shape() != input_shape_ || input.strides() != input_strides_ ||
        input.dtype() != input_type_ || out.shape() != out_shape_ ||
        out.strides() != out_strides_ || out.dtype() != out_type_ ||
        output_size != output_size_ || align_corners != align_corners_ ||
        scales_h != scales_h_ || scales_w != scales_w_ ||
        out.device().index() != device_index_)
      throw std::invalid_argument(
          "MARS UpsampleBilinear2d metadata changed after Make");
    Validate(input, output_size, align_corners, scales_h, scales_w, out);
    mars_upsample_bilinear2d_detail::Layout layout{};
    layout.channels = input.shape()[1];
    layout.input_height = input.shape()[2];
    layout.input_width = input.shape()[3];
    layout.output_height = out.shape()[2];
    layout.output_width = out.shape()[3];
    for (std::size_t d = 0; d < 4; ++d)
      layout.input_strides[d] = static_cast<std::size_t>(input.strides()[d]);
    layout.align_corners = align_corners;
    layout.scale_height =
        align_corners ? (layout.output_height > 1
                             ? static_cast<float>(layout.input_height - 1) /
                                   static_cast<float>(layout.output_height - 1)
                             : 0.0F)
                      : static_cast<float>(layout.input_height) /
                            static_cast<float>(layout.output_height);
    layout.scale_width =
        align_corners ? (layout.output_width > 1
                             ? static_cast<float>(layout.input_width - 1) /
                                   static_cast<float>(layout.output_width - 1)
                             : 0.0F)
                      : static_cast<float>(layout.input_width) /
                            static_cast<float>(layout.output_width);
    mars_upsample_bilinear2d_detail::Launch(
        input.data(), out.data(), input.dtype(), layout, out.numel(),
        static_cast<hcStream_t>(stream_ ? stream_ : 0));
  }

 private:
  static bool CheckedContiguous(const Tensor tensor) {
    std::size_t expected = 1;
    for (std::size_t i = 4; i > 0; --i) {
      if (tensor.shape()[i - 1] == 1) continue;
      if (expected > static_cast<std::size_t>(
                         std::numeric_limits<Tensor::Stride>::max()) ||
          tensor.strides()[i - 1] != static_cast<Tensor::Stride>(expected) ||
          expected >
              std::numeric_limits<std::size_t>::max() / tensor.shape()[i - 1])
        return false;
      expected *= tensor.shape()[i - 1];
    }
    return true;
  }
  static bool Overlaps(const void* a, std::size_t a_bytes, const void* b,
                       std::size_t b_bytes) {
    const auto first = reinterpret_cast<std::uintptr_t>(a);
    const auto second = reinterpret_cast<std::uintptr_t>(b);
    const auto max = std::numeric_limits<std::uintptr_t>::max();
    return a_bytes > max - first || b_bytes > max - second ||
           (first < second + b_bytes && second < first + a_bytes);
  }
  static void Validate(const Tensor input,
                       const std::vector<std::int64_t>& output_size,
                       bool align_corners, std::optional<double> scales_h,
                       std::optional<double> scales_w, Tensor out) {
    if (!Supports(input, output_size, align_corners, scales_h, scales_w, out,
                  true))
      throw std::invalid_argument(
          "unsupported MARS UpsampleBilinear2d metadata, device or alias");
  }
};
}  // namespace infini::ops

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>



namespace infini::ops::mars_upsample_bilinear2d_detail {
template <typename T>
__device__ float ToFloat(T value);
template <>
__device__ inline float ToFloat<float>(float value) {
  return value;
}
template <>
__device__ inline float ToFloat<__half>(__half value) {
  return __half2float(value);
}
template <>
__device__ inline float ToFloat<__nv_bfloat16>(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <typename T>
__device__ T FromFloat(float value);
template <>
__device__ inline float FromFloat<float>(float value) {
  return value;
}
template <>
__device__ inline __half FromFloat<__half>(float value) {
  return __float2half_rn(value);
}
template <>
__device__ inline __nv_bfloat16 FromFloat<__nv_bfloat16>(float value) {
  return __float2bfloat16_rn(value);
}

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
    const float v00 = ToFloat(input[base + h0 * layout.input_strides[2] +
                                    w0 * layout.input_strides[3]]);
    const float v01 = ToFloat(input[base + h0 * layout.input_strides[2] +
                                    w1 * layout.input_strides[3]]);
    const float v10 = ToFloat(input[base + h1 * layout.input_strides[2] +
                                    w0 * layout.input_strides[3]]);
    const float v11 = ToFloat(input[base + h1 * layout.input_strides[2] +
                                    w1 * layout.input_strides[3]]);
    const float top = (1.0F - w1_weight) * v00 + w1_weight * v01;
    const float bottom = (1.0F - w1_weight) * v10 + w1_weight * v11;
    out[pos] = FromFloat<T>((1.0F - h1_weight) * top + h1_weight * bottom);
  }
}
}  // namespace infini::ops::mars_upsample_bilinear2d_detail

#include <algorithm>
#include <stdexcept>

namespace infini::ops::mars_upsample_bilinear2d_detail {
namespace {
template <typename T>
void Submit(const void* input, void* out, Layout layout,
            std::size_t output_count, hcStream_t stream) {
  constexpr unsigned kThreads = 256;
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>((output_count - 1) / kThreads + 1, 65535));
  UpsampleBilinear2dKernel<T><<<blocks, kThreads, 0, stream>>>(
      static_cast<const T*>(input), static_cast<T*>(out), layout, output_count);
}
}  // namespace

inline void Launch(const void* input, void* out, DataType dtype, Layout layout,
            std::size_t output_count, hcStream_t stream) {
  switch (dtype) {
    case DataType::kFloat16:
      Submit<__half>(input, out, layout, output_count, stream);
      break;
    case DataType::kBFloat16:
      Submit<__nv_bfloat16>(input, out, layout, output_count, stream);
      break;
    case DataType::kFloat32:
      Submit<float>(input, out, layout, output_count, stream);
      break;
    default:
      throw std::invalid_argument("MARS UpsampleBilinear2d unsupported dtype");
  }
  const auto status = hcGetLastError();
  if (status != hcSuccess) throw std::runtime_error(hcGetErrorString(status));
}
}  // namespace infini::ops::mars_upsample_bilinear2d_detail

#endif
