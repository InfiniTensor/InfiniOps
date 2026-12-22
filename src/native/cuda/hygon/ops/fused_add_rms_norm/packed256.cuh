#pragma once
#include <type_traits>

#include "native/cuda/hygon/ops/rms_norm/norm_retained.cuh"
namespace infini::ops::hygon_norm_fastbits {
using hygon_norm_retained::Sum64;
template <class T>
static __device__ __forceinline__ float Unpack(unsigned bits) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>)
    return __uint_as_float(bits << 16);
  else
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}
template <class T>
static __device__ __forceinline__ unsigned Pack(float value) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const unsigned bits = __float_as_uint(value);
    const unsigned rounded = (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
    // Match the installed DTK rule, including its canonical positive NaN.
    return (bits & 0x7fffffffU) > 0x7f800000U ? 0x7fffU : rounded;
  } else
    return __half_as_ushort(__float2half_rn(value));
}
template <class T>
static __device__ __forceinline__ unsigned AddPair(unsigned a, unsigned b,
                                                   float& ss) {
  const unsigned lo = Pack<T>(Unpack<T>(a) + Unpack<T>(b));
  const unsigned hi = Pack<T>(Unpack<T>(a >> 16) + Unpack<T>(b >> 16));
  const float l = Unpack<T>(lo), h = Unpack<T>(hi);
  ss = __fmaf_rn(l, l, ss);
  ss = __fmaf_rn(h, h, ss);
  return lo | (hi << 16);
}
template <class T>
static __device__ __forceinline__ unsigned OutputPair(unsigned value,
                                                      unsigned weight,
                                                      float inv,
                                                      bool weighted) {
  float a = __fmul_rn(Unpack<T>(value), inv),
        b = __fmul_rn(Unpack<T>(value >> 16), inv);
  if (weighted) {
    a = __fmul_rn(a, Unpack<T>(weight));
    b = __fmul_rn(b, Unpack<T>(weight >> 16));
  }
  return Pack<T>(a) | (Pack<T>(b) << 16);
}
}  // namespace infini::ops::hygon_norm_fastbits
namespace infini::ops::hygon_norm_fastbits {
using hygon_norm_retained::Sum64;
// One contiguous four-value vector per thread, keeping the 256-thread row.
// Disjoint aligned buffers only; the host wrapper keeps the original fallback.
template <class T, bool Dpp>
__global__ void FusedPacked256(T* __restrict__ input, int64_t xs,
                               T* __restrict__ residual, int64_t rs,
                               const T* __restrict__ weight, float eps) {
  auto* x = reinterpret_cast<uint2*>(input + blockIdx.x * xs);
  auto* r = reinterpret_cast<uint2*>(residual + blockIdx.x * rs);
  const auto* w = reinterpret_cast<const uint2*>(weight);
  const int i = threadIdx.x;
  const uint2 a = x[i], b = r[i];
  const uint2 weights = weight ? w[i] : make_uint2(0, 0);
  float ss = 0;
  uint2 rounded;
  rounded.x = AddPair<T>(a.x, b.x, ss);
  rounded.y = AddPair<T>(a.y, b.y, ss);
  float inverse;
  if constexpr (Dpp) {
    __shared__ float partial[4];
    const float sum = Sum64(ss);
    if ((i & 63) == 0) partial[i / 64] = sum;
    __syncthreads();
    inverse = rsqrtf(
        ((partial[0] + partial[1]) + (partial[2] + partial[3])) / 1024.f + eps);
  } else {
    using Reduction = cub::BlockReduce<float, 256>;
    __shared__ typename Reduction::TempStorage temp;
    __shared__ float inv;
    ss = Reduction(temp).Sum(ss);
    if (i == 0) inv = rsqrtf(ss / 1024.f + eps);
    __syncthreads();
    inverse = inv;
  }
  r[i] = rounded;
  x[i] = make_uint2(
      OutputPair<T>(rounded.x, weights.x, inverse, weight != nullptr),
      OutputPair<T>(rounded.y, weights.y, inverse, weight != nullptr));
}
}  // namespace infini::ops::hygon_norm_fastbits
