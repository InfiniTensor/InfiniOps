#pragma once
#include <cuda_runtime.h>

#include "native/cuda/iluvatar/caster.cuh"
namespace infini::ops::iluvatar_dynamic_int8 {
constexpr unsigned kThreads = 128;
// Keep a BF16 row in registers across the reduction. The dense projection
// and shared expert use different rounding for the reciprocal scale.
template <int Width, bool DirectRatio>
static __global__ void QuantizeRow(const __nv_bfloat16* input, int8_t* output,
                                   float* scales) {
  constexpr unsigned threads = Width / 8;
  const unsigned t = threadIdx.x, row = blockIdx.x;
  const uint4 packed = reinterpret_cast<const uint4*>(input)[row * threads + t];
  const auto* elements = reinterpret_cast<const __nv_bfloat16*>(&packed);
  float v[8], peak = 1.e-10f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = __bfloat162float(elements[i]);
    peak = fmaxf(peak, fabsf(v[i]));
  }
  __shared__ float maxima[threads / 32];
#pragma unroll
  for (int step = 16; step > 0; step /= 2)
    peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, step));
  if (t % 32 == 0) maxima[t / 32] = peak;
  __syncthreads();
  peak = maxima[0];
#pragma unroll
  for (int i = 1; i < threads / 32; ++i) peak = fmaxf(peak, maxima[i]);
  const float scale = peak / 127.f;
  if (!t) scales[row] = scale;
  const float inverse = DirectRatio ? 127.f / peak : 1.f / scale;
  uint2 result;
  auto* bytes = reinterpret_cast<int8_t*>(&result);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    bytes[i] = max(-127, min(127, __float2int_rn(v[i] * inverse)));
  reinterpret_cast<uint2*>(output)[row * threads + t] = result;
}

template <typename T, bool DirectRatio = false>
__global__ void Quantize(const T* input, int8_t* output, float* scales,
                         size_t rows, size_t width) {
  __shared__ float maximum[kThreads];
  const unsigned lane = threadIdx.x;
  for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const T* in = input + row * width;
    auto* out = output + row * width;
    float local = 0.0f;
    for (size_t i = lane; i < width; i += kThreads) {
      local = fmaxf(
          local,
          fabsf(Caster<Device::Type::kIluvatar>::template Cast<float>(in[i])));
    }
    maximum[lane] = local;
    __syncthreads();
    for (unsigned step = kThreads / 2; step; step /= 2) {
      if (lane < step)
        maximum[lane] = fmaxf(maximum[lane], maximum[lane + step]);
      __syncthreads();
    }
    const float absmax = fmaxf(maximum[0], 1.0e-10f);
    const float scale = absmax / 127.0f;
    // Dense W8A8 computes the quantization multiplier from the unrounded
    // maximum.
    const float inverse = DirectRatio ? 127.0f / absmax : 1.0f / scale;
    if (lane == 0) scales[row] = scale;
    for (size_t i = lane; i < width; i += kThreads) {
      const int q = __float2int_rn(
          Caster<Device::Type::kIluvatar>::template Cast<float>(in[i]) *
          inverse);
      out[i] = static_cast<int8_t>(min(max(q, -127), 127));
    }
    __syncthreads();
  }
}

}  // namespace infini::ops::iluvatar_dynamic_int8
