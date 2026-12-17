#include "kernel.h"
#include "native/cuda/moore/caster.cuh"

namespace infini::ops::moore_i8_gemm_detail {
namespace {
template <typename T>
__global__ void Dequantize(T* output, const int32_t* accumulator,
                           const float* input_scale, const float* weight_scale,
                           const T* bias, size_t m, size_t n,
                           int64_t bias_row_stride, int64_t bias_col_stride) {
  const size_t first = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (first >= m * n) return;
  const size_t row = first / n, col = first % n;
  const int4 values = *reinterpret_cast<const int4*>(accumulator + first);
  const float4 scales = *reinterpret_cast<const float4*>(weight_scale + col);
  const auto* integers = reinterpret_cast<const int32_t*>(&values);
  const auto* channels = reinterpret_cast<const float*>(&scales);
  const float scale = input_scale[row];
  alignas(16) T result[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float value = (float(integers[i]) * scale) * channels[i];
    if (bias)
      value += Caster<Device::Type::kMoore>::Cast<float>(
          bias[row * bias_row_stride + (col + i) * bias_col_stride]);
    result[i] = Caster<Device::Type::kMoore>::Cast<T>(value);
  }
  if constexpr (sizeof(T) == 2)
    *reinterpret_cast<uint2*>(output + first) =
        *reinterpret_cast<const uint2*>(result);
  else
    *reinterpret_cast<float4*>(output + first) =
        *reinterpret_cast<const float4*>(result);
}
}  // namespace

void Epilogue(void* output, const int32_t* accumulator,
              const float* input_scale, const float* weight_scale,
              const void* bias, DataType dtype, size_t m, size_t n,
              int64_t bias_row_stride, int64_t bias_col_stride,
              musaStream_t stream) {
  if (!m) return;
  const size_t output_alignment = dtype == DataType::kFloat32 ? 16 : 8;
  if (reinterpret_cast<uintptr_t>(accumulator) % 16 ||
      reinterpret_cast<uintptr_t>(weight_scale) % 16 ||
      reinterpret_cast<uintptr_t>(output) % output_alignment)
    throw std::invalid_argument(
        "Moore I8Gemm epilogue requires aligned vectors");
  DispatchFunc<
      List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>>(
      dtype,
      [&](auto tag) {
        using T = TypeMapType<Device::Type::kMoore, decltype(tag)::value>;
        Dequantize<<<(m * n + 1023) / 1024, 256, 0, stream>>>(
            static_cast<T*>(output), accumulator, input_scale, weight_scale,
            static_cast<const T*>(bias), m, n, bias_row_stride,
            bias_col_stride);
      },
      "Moore I8Gemm epilogue");
  if (musaGetLastError() != musaSuccess)
    throw std::runtime_error("Moore I8Gemm epilogue launch failed");
}
}  // namespace infini::ops::moore_i8_gemm_detail
