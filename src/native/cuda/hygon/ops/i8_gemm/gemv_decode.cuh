#pragma once
#include <cuda_runtime.h>

#include <type_traits>

#include "native/cuda/hygon/caster.cuh"

namespace infini::ops::hygon_i8_gemm {
template <class T>
__device__ inline T RoundOutput(float value) {
#if defined(__gfx936__)
  if constexpr (std::is_same_v<T, __half>) {
    // DTK may fold FP32 multiply -> _Float16 into different midpoint rounding.
    // An explicit conversion preserves the public separate-FP32-then-RNE rule.
    unsigned bits;
    asm("v_cvt_f16_f32 %0, %1" : "=v"(bits) : "v"(value));
    __half_raw raw;
    raw.x = static_cast<unsigned short>(bits);
    return __half(raw);
  }
#endif
  return Caster<Device::Type::kHygon>::template Cast<T>(value);
}

// One subgroup per output avoids a matrix tile with fifteen unused rows.
// Callers require aligned INT8 input, K divisible by four, and a safe INT32
// sum.
template <int Width, class T>
__global__ void GemvPacked(T* out, const int8_t* x, const int8_t* weight,
                           const float* xs, const float* ws, const T* bias,
                           int n, int k, ptrdiff_t bias_col) {
  static_assert(Width == 32 || Width == 64);
  const int lane = threadIdx.x % Width;
  const int col = blockIdx.x * (256 / Width) + threadIdx.x / Width;
  if (col >= n) return;
  const int32_t* a = reinterpret_cast<const int32_t*>(x);
  const int32_t* b =
      reinterpret_cast<const int32_t*>(weight + static_cast<size_t>(col) * k);
  int32_t sum = 0;
  for (int i = lane; i < k / 4; i += Width)
    sum = __builtin_amdgcn_sdot4(__ldg(a + i), __ldg(b + i), sum, false);
#pragma unroll
  for (int step = Width / 2; step; step /= 2)
    sum += __shfl_down_sync(0xffffffffffffffffull, sum, step, Width);
  if (lane == 0) {
    using Convert = Caster<Device::Type::kHygon>;
    float scale = __fmul_rn(xs[0], ws[col]);
#if defined(__gfx936__)
    asm volatile("" : "+v"(scale));
#endif
    float value = __fmul_rn(static_cast<float>(sum), scale);
    if (bias) value += Convert::template Cast<float>(bias[col * bias_col]);
#if defined(__gfx936__)
    asm volatile("" : "+v"(value));
#endif
    out[col] = RoundOutput<T>(value);
  }
}
}  // namespace infini::ops::hygon_i8_gemm
