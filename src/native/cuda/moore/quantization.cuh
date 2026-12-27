#ifndef INFINI_OPS_MOORE_QUANTIZATION_CUH_
#define INFINI_OPS_MOORE_QUANTIZATION_CUH_

#include <musa_fp8.h>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/low_precision.cuh"

namespace infini::ops::moore_quantization_detail {
__device__ inline float PowerOfTwoScale(float raw) {
  const int bits = __float_as_int(raw);
  const int exponent = ((bits >> 23) & 255) - 127 + ((bits & 0x7fffff) != 0);
  return __int_as_float((exponent + 127) << 23);
}

// Each warp reads its complete group before writing, including in-place use.
template <typename T, int GroupSize, bool Fp4>
__global__ void QuantizeDequant(const T* input, T* out, size_t groups) {
  const size_t group =
      static_cast<size_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (group >= groups) return;
  const int lane = threadIdx.x % 32;
  float values[GroupSize / 32];
  float maximum = 0;
#pragma unroll
  for (int i = 0; i < GroupSize / 32; ++i) {
    values[i] = Caster<Device::Type::kMoore>::Cast<float>(
        input[group * GroupSize + lane + i * 32]);
    maximum = fmaxf(maximum, fabsf(values[i]));
  }
  for (int offset = 16; offset; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
  constexpr float limit = Fp4 ? 6.0f : 448.0f;
  constexpr float floor = Fp4 ? 6.0f * 0x1p-126f : 1e-4f;
  const float scale = PowerOfTwoScale(fmaxf(maximum, floor) *
                                      (Fp4 ? 1.0f / 6.0f : 1.0f / 448.0f));
#pragma unroll
  for (int i = 0; i < GroupSize / 32; ++i) {
    const float scaled = fminf(limit, fmaxf(-limit, values[i] / scale));
    const float quantized = Fp4 ? moore_low_precision::RoundE2m1(scaled)
                                : static_cast<float>(__mt_fp8_e4m3(scaled));
    out[group * GroupSize + lane + i * 32] =
        Caster<Device::Type::kMoore>::Cast<T>(quantized * scale);
  }
}
}  // namespace infini::ops::moore_quantization_detail
#endif
