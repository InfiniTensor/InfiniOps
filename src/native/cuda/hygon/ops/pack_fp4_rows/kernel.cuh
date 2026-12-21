#pragma once
#include "native/cuda/hygon/caster.cuh"

namespace infini::ops::fp4_rows {
using Cast = Caster<Device::Type::kHygon>;

// Avoid relying on the vendor's native FP8 format (FNUZ on some devices).
template <int Group>
__device__ inline uint8_t EncodeScale(float peak) {
  if constexpr (Group == 32) {
    float scale = fmaxf(peak, 6.f * 0x1p-126f) * (1.f / 6.f);
    unsigned bits = __float_as_uint(scale);
    return (bits >> 23) + ((bits & 0x7fffff) != 0);
  } else {
    float scale = fminf(fmaxf(peak * (1.f / 6.f), 0x1p-9f), 448.f);
    if (scale < 0x1p-6f) return __float2int_rn(scale * 512.f);
    unsigned bits = __float_as_uint(scale);
    bits += 0x7ffff + ((bits >> 20) & 1);
    return (bits >> 20) - (120 << 3);
  }
}

template <int Group>
__device__ inline float Scale(unsigned v) {
  if constexpr (Group == 32) return __uint_as_float(v << 23);
  return v < 8 ? v * 0x1p-9f : __uint_as_float((v + (120u << 3)) << 20);
}

__device__ inline unsigned Encode(float x, float s) {
  // E2M1 halfway values round to the even code.
  float v = fabsf(x);
  unsigned mag = (v > 0.25f * s) + (v >= 0.75f * s) + (v > 1.25f * s) +
                 (v >= 1.75f * s) + (v > 2.5f * s) + (v >= 3.5f * s) +
                 (v > 5.f * s);
  return mag | (x < 0 ? 8 : 0);
}

template <int Group>
__device__ inline float Decode(unsigned code, unsigned scale) {
  const int m = code & 7;
  float mag = m < 4 ? 0.5f * m : m < 6 ? float(m - 2) : float(2 * m - 8);
  return (code & 8 ? -mag : mag) * Scale<Group>(scale);
}

template <int Group>
__global__ void Pack(const __nv_bfloat16* data, const int* ids, uint8_t* packed,
                     int64_t numel, int width, int capacity) {
  const int stride = width / 2 + width / Group;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < numel;
       i += int64_t(gridDim.x) * blockDim.x) {
    int dst = ids[i / width];
    if (dst < 0 || dst >= capacity) continue;
    int col = i % width;
    float x = Cast::Cast<float>(data[i]);
    float peak = fabsf(x);
#pragma unroll
    for (int d = Group / 2; d; d /= 2)
      peak = fmaxf(peak, __shfl_xor(peak, d, Group));
    auto code = EncodeScale<Group>(peak);
    auto lo = Encode(x, Scale<Group>(code));
    auto hi = __shfl_xor(lo, 1, Group);
    auto row = packed + int64_t(dst) * stride;
    if (!(col % Group)) row[width / 2 + col / Group] = code;
    if (!(col & 1)) row[col / 2] = lo | (hi << 4);
  }
}

template <int Group>
__global__ void Unpack(__nv_bfloat16* data, const int* ids,
                       const uint8_t* packed, int64_t numel, int width,
                       int capacity) {
  const int stride = width / 2 + width / Group;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < numel;
       i += int64_t(gridDim.x) * blockDim.x) {
    int src = ids[i / width];
    float x = 0;
    if (src >= 0 && src < capacity) {
      auto row = packed + int64_t(src) * stride;
      int col = i % width;
      unsigned code = (row[col / 2] >> (4 * (col & 1))) & 15;
      x = Decode<Group>(code, row[width / 2 + col / Group]);
    }
    data[i] = Cast::Cast<__nv_bfloat16>(x);
  }
}
}  // namespace infini::ops::fp4_rows
