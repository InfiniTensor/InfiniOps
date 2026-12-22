#pragma once

#include <cuda_runtime.h>

#include "native/cuda/hygon/caster.cuh"

namespace infini::ops::hygon_dynamic_int8 {

__device__ __forceinline__ float Divide127(float x) {
  if (!isfinite(x)) return x / 127.0f;
  constexpr float reciprocal = 0x1.020408p-7f;
  float q = __fmul_rn(x, reciprocal);
  float residual = fmaf(-q, 127.0f, x);
  return fmaf(residual, reciprocal, q);
}

// Aligned four-element loads and packed INT8 writes reduce memory instructions.
template <class T>
struct alignas(sizeof(T) * 4) QuantPack4 {
  T v[4];
};
// Retain a fixed-width row in registers; one wave needs no block barriers.
// Wider cooperative blocks trade fewer values per thread for two barriers.
template <typename T, int Width, int Threads = 128, bool DirectRatio = true,
          bool Tree = false>
__global__ __launch_bounds__(Threads) void QuantizePackedReplay(const T* input,
                                                                int8_t* output,
                                                                float* scales,
                                                                size_t rows) {
  static_assert(Width % (Threads * 4) == 0,
                "Packed row must divide the launch size");
  constexpr int kWave = 64;
  constexpr int kValues = Width / Threads;
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  __shared__ float wave_maxima[Threads / kWave];
  {
    const size_t row = blockIdx.x;
    float values[kValues];
    float maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < kValues / 4; ++i) {
      const auto packed = *reinterpret_cast<const QuantPack4<T>*>(
          input + row * Width + tid * 4 + i * Threads * 4);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        values[i * 4 + j] =
            Caster<Device::Type::kHygon>::template Cast<float>(packed.v[j]);
        maximum = fmaxf(maximum, fabsf(values[i * 4 + j]));
      }
    }
#if defined(__gfx936__)
    uint32_t a = __float_as_uint(maximum);
    uint32_t b = __builtin_amdgcn_mov_dpp(a, 0xb1, 0xf, 0xf, false);
    a = a > b ? a : b;
    b = __builtin_amdgcn_mov_dpp(a, 0x4e, 0xf, 0xf, false);
    a = a > b ? a : b;
    b = __builtin_amdgcn_mov_dpp(a, 0x141, 0xf, 0xf, false);
    a = a > b ? a : b;
    b = __builtin_amdgcn_mov_dpp(a, 0x140, 0xf, 0xf, false);
    a = a > b ? a : b;
    b = __builtin_amdgcn_mov_dpp(a, 0x142, 0xa, 0xf, false);
    a = a > b ? a : b;
    b = __builtin_amdgcn_mov_dpp(a, 0x143, 0xc, 0xf, false);
    a = a > b ? a : b;
    maximum = __uint_as_float(__builtin_amdgcn_readlane(a, 63));
#else
#pragma unroll
    for (int offset = kWave / 2; offset; offset >>= 1) {
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffffffffffull, maximum,
                                               offset, kWave));
    }
#endif
    if constexpr (Threads > kWave) {
      if (lane == 0) wave_maxima[tid / kWave] = maximum;
      __syncthreads();
      if constexpr (Tree) {
        maximum = wave_maxima[lane & (Threads / kWave - 1)];
#pragma unroll
        for (int offset = 1; offset < Threads / kWave; offset *= 2)
          maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffffffffffull,
                                                   maximum, offset, 64));
      } else {
#pragma unroll
        for (int i = 0; i < Threads / kWave; ++i)
          maximum = fmaxf(maximum, wave_maxima[i]);
      }
    }
    // Preserve the new API's direct ratio, scale floor and ties-to-even rule.
    const float absmax = fmaxf(maximum, 1.0e-10f);
    const float scale = Divide127(absmax);
    const float inverse = DirectRatio ? 127.0f / absmax : 1.0f / scale;
    if (tid == 0) scales[row] = scale;
#pragma unroll
    for (int i = 0; i < kValues / 4; ++i) {
      uint32_t packed = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int q = __float2int_rn(values[i * 4 + j] * inverse);
        packed |=
            static_cast<uint32_t>(static_cast<uint8_t>(min(max(q, -127), 127)))
            << (8 * j);
      }
      *reinterpret_cast<uint32_t*>(output + row * Width + tid * 4 +
                                   i * Threads * 4) = packed;
    }
    // Blocks may process several rows when the grid is capped.
  }
}

}  // namespace infini::ops::hygon_dynamic_int8
