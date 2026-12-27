#pragma once

#include "native/cuda/iluvatar/caster.cuh"

namespace infini::ops::iluvatar_gemv {

constexpr int kThreads = 256;

__device__ inline float WarpMax(float v) {
  for (int step = 16; step; step /= 2)
    v = fmaxf(v, __shfl_down_sync(0xffffffff, v, step, 32));
  return v;
}

template <bool Packed, typename T>
__global__ void Quantize(const T* x, int* q, float* sx, int width) {
  __shared__ float peaks[kThreads / 32];
  const int t = threadIdx.x;
  const size_t row = blockIdx.x;
  x += row * width;
  q += row * (width / 4);
  float peak = 0;
  for (int j = t; j < width; j += kThreads)
    peak = fmaxf(peak, fabsf(float(x[j])));
  peak = WarpMax(peak);
  if (t % 32 == 0) peaks[t / 32] = peak;
  __syncthreads();
  if (t < 32) {
    peak = WarpMax(t < kThreads / 32 ? peaks[t] : 0.f);
    if (t == 0) {
      // Match tensor / scalar in ATen. Direct division can shift a half
      // step across the nearest-even boundary (e.g. peak = 2.734375).
      peaks[0] = fmaxf(peak * (1.f / 127.f), 1.e-8f);
      sx[row] = peaks[0];
    }
  }
  __syncthreads();
  const float s = peaks[0];
  for (int j = t; j < width / 4; j += kThreads) {
    unsigned word = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float v = float(x[j * 4 + i]) / s;
      const int a = __float2int_rn(fmaxf(-127.f, fminf(127.f, v)));
      word |= (unsigned(a) & 255u) << (8 * i);
    }
    // Only TN v2 needs adjacent words for the low and high nibbles.
    if constexpr (Packed)
      q[(j / 8) * 8 + (j % 4) * 2 + (j % 8) / 4] = int(word);
    else
      q[j] = int(word);
  }
}

__device__ inline int SignExtend(unsigned bytes) {
  // Replicate bit 3 through bits 3..7 without carrying into the next byte.
  return int((bytes & 0x07070707u) | ((bytes & 0x08080808u) * 31u));
}

template <bool Packed, typename T>
__global__ void Project(T* out, const int* q, const float* sx,
                        const int* weight, const float* scale, int cols,
                        int words, int count) {
  const int lane = threadIdx.x % 32;
  const int index = blockIdx.x * (kThreads / 32) + threadIdx.x / 32;
  if (index >= count) return;
  const int row = index / cols;
  const int col = index % cols;
  weight += size_t(col) * words;
  int acc = 0;
  if constexpr (Packed) {
    const auto* activations =
        reinterpret_cast<const int2*>(q) + size_t(row) * words;
    for (int j = lane; j < words; j += 32) {
      const unsigned w = weight[j];
      const int2 a = activations[j];
      acc = __dp4a(a.x, SignExtend(w), acc);
      acc = __dp4a(a.y, SignExtend(w >> 4), acc);
    }
  } else {
    q += size_t(row) * words;
    for (int j = lane; j < words; j += 32) acc = __dp4a(q[j], weight[j], acc);
  }
  for (int step = 16; step; step /= 2)
    acc += __shfl_down_sync(0xffffffff, acc, step, 32);
  if (lane == 0) {
    float sw = scale[col];
    if constexpr (Packed) sw *= 18.f;
    // Preserve the two FP32 multiplies in the order used by V4 linear.
    const float value = (float(acc) * sx[row]) * sw;
    out[index] = Caster<Device::Type::kIluvatar>::template Cast<T>(value);
  }
}

}  // namespace infini::ops::iluvatar_gemv
