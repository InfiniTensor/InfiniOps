#pragma once
#include <type_traits>

#include "quant_scale.cuh"
namespace infini::ops::hygon_dynamic_int8 {
// Only used for the absmax of FP16 data after the existing 1e-10 floor.
// Exhaustive half encoding validation is required before using this path.
__device__ __forceinline__ float HalfInverse127(float x) {
#if defined(__gfx936__)
  if (!isfinite(x)) return 127.0f / x;
  float r = __builtin_amdgcn_rcpf(x);
  r = fmaf(r, fmaf(-x, r, 1.0f), r);
  float q = __fmul_rn(127.0f, r);
  return fmaf(fmaf(-x, q, 127.0f), r, q);
#else
  return 127.0f / x;
#endif
}
template <typename T, int Width, int Threads = 128, bool DirectRatio = true,
          bool Tree = false>
__global__ __launch_bounds__(Threads) void QuantizeHalfRefine(const T* input,
                                                              int8_t* output,
                                                              float* scales,
                                                              size_t rows) {
  static_assert(std::is_same_v<T, __half>, "Bounded inverse is FP16-only");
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
    const float inverse = DirectRatio ? HalfInverse127(absmax) : 1.0f / scale;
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
