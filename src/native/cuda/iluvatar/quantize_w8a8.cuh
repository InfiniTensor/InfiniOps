#pragma once

#include <cstdint>

#include "native/cuda/iluvatar/caster.cuh"

namespace infini::ops::iluvatar_i8 {

// The input multiplier and product are rounded to BF16. SwiGLU instead
// uses an FP32 peak and narrows only the numerator before quantization.
template <bool Swiglu, int K = 0, typename T>
__device__ __forceinline__ void QuantizeRow(const T* input, int8_t* out,
                                            float* scales, int width, int row) {
  static_assert(K >= 0 && K % 256 == 0);
  constexpr int Tiles = K ? K / 256 : 1;
  if constexpr (K) width = K;
  const int lane = threadIdx.x;
  const T* x = input + row * (Swiglu ? 2 * width : width);
  auto value = [&](int j) {
    const float g = float(x[j]);
    if constexpr (Swiglu)
      return g * __fdividef(1.f, 1.f + __expf(-g)) * float(x[width + j]);
    return g;
  };
  // Fixed-width decode retains one value per tile through the peak reduction.
  // Dynamic widths keep only the first value and stream the remaining tiles.
  float cached[Tiles];
  cached[0] = lane < width ? value(lane) : 0.f;
  float peak = fabsf(cached[0]);
#pragma unroll
  for (int i = 1; i < Tiles; ++i) {
    cached[i] = value(lane + 256 * i);
    peak = fmaxf(peak, fabsf(cached[i]));
  }
  for (int j = lane + 256 * Tiles; j < width; j += 256)
    peak = fmaxf(peak, fabsf(value(j)));
  __shared__ float peaks[256];
  peaks[lane] = peak;
  __syncthreads();
  // Keep the 128, 64, 32, ..., 1 max tree, including nonfinite inputs.
  // The first warp folds eight stripes before reducing its 32 lanes.
  if (lane < 32) {
    float stripe[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = lane + 32 * i;
      stripe[i] = fmaxf(peaks[j], peaks[j + 128]);
    }
    peak = fmaxf(fmaxf(stripe[0], stripe[2]), fmaxf(stripe[1], stripe[3]));
    for (int step = 16; step; step /= 2)
      peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, step, 32));
    if (!lane) peaks[0] = peak;
  }
  __syncthreads();
  const float scale = Swiglu ? peaks[0] / 127.f : peaks[0] * (1.f / 127.f);
  if (!lane) scales[row] = scale;
  auto narrow = [](float v) {
    // CoreX can fold a BF16 round trip into the next conversion for
    // lanes beyond the first tile. Preserve round-to-nearest-even.
    const unsigned bits = __float_as_uint(v);
    const unsigned rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    return __uint_as_float(rounded & 0xffff0000u);
  };
  // SwiGLU rounds the reciprocal in FP32 before multiplication. Dividing
  // the BF16 numerator directly can move a half-integer across a tie.
  const float multiplier = Swiglu ? (scale > 0.f ? 1.f / scale : 0.f)
                                  : narrow(1.f / fmaxf(scale, 1.e-8f));
  auto store = [&](int j, float v) {
    float q = 0.f;
    if constexpr (!Swiglu) {
      q = narrow(v * multiplier);
    } else if (scale > 0.f) {
      const float numerator = narrow(v);
      q = isfinite(multiplier) ? numerator * multiplier : numerator / scale;
    }
    out[row * width + j] =
        static_cast<int8_t>(__float2int_rn(fmaxf(-127.f, fminf(127.f, q))));
  };
  if constexpr (K) {
#pragma unroll
    for (int i = 0; i < Tiles; ++i) store(lane + i * 256, cached[i]);
  } else {
    for (int j = lane; j < width; j += 256)
      store(j, j == lane ? cached[0] : value(j));
  }
}

template <bool Swiglu, typename T>
__global__ void Quantize(const T* input, int8_t* out, float* scales,
                         int width) {
  QuantizeRow<Swiglu>(input, out, scales, width, blockIdx.x);
}

}  // namespace infini::ops::iluvatar_i8
