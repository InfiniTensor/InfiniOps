#pragma once
#include <hcr/hc_runtime.h>

#include "native/cuda/mars/caster.cuh"
namespace infini::ops::mars_gqa {
namespace {
// A 64-lane wave computes one 64-token shard for all eight heads.
// The 16x16 BF16 MMA has 16 columns per wave and four rows per lane.
// Use columns 0..7 for heads and the other columns as register padding.
// Read eight adjacent V coordinates per lane. Each lane owns one group
// of four tokens. The transposed output layout is undone in Combine.
using B = __hpcc_bfloat16;
using I = int __attribute__((ext_vector_type(2)));
using F = float __attribute__((ext_vector_type(4)));
__device__ I Load4(const B* x) { return *reinterpret_cast<const I*>(x); }
template <bool WideKey>
__global__ void Tile(const B* q, const B* k, const B* v, const int* length,
                     const int* pages, float* lse, float* partial, int64_t qs,
                     int pages_per_row, float scale) {
  int b = blockIdx.y, t = threadIdx.x, h = t % 16, r = t / 16, p = blockIdx.x;
  int base = p * 64, n = length[b] - base;
  if (n <= 0) return;
  int64_t kv = (pages[b * pages_per_row + p / 4] * 256LL + base % 256) * 128;
  __shared__ float mx[64];
  alignas(16) B vs[16][8];
#pragma unroll
  for (int i = 0; i < 16; i++) {
    int j = i / 4 * 16 + r * 4 + i % 4;
    // The shard is nonempty. Redirect masked lanes to a valid token
    // before loading so padding (including NaNs) is never consumed.
    int safe = j < n ? j : 0;
    *reinterpret_cast<int4*>(vs[i]) =
        *reinterpret_cast<const int4*>(v + kv + safe * 128 + h * 8);
  }
  // Each quarter wave consumes a contiguous 32-element stripe of K.
  // Q uses the same permutation along the reduction dimension.
  I Q[8];
#pragma unroll
  for (int d = 0; d < 8; d++)
    Q[d] = Load4(q + b * qs + (h % 8) * 128 + (d * 4 + r * 32));
  F a[4] = {};
#pragma unroll
  for (int d = 0; d < 8; d += 2) {
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const B* ptr = k + kv + (s * 16 + h) * 128 + d * 4 + r * 32;
      // Adjacent MMA fragments share one 16-byte load when aligned.
      I lo, hi;
      if constexpr (WideKey) {
        int4 pair = *reinterpret_cast<const int4*>(ptr);
        lo = I{pair.x, pair.y};
        hi = I{pair.z, pair.w};
      } else {
        lo = Load4(ptr);
        hi = Load4(ptr + 4);
      }
      a[s] = __builtin_htc_mma_16x16x16bf16(lo, Q[d], a[s]);
      a[s] = __builtin_htc_mma_16x16x16bf16(hi, Q[d + 1], a[s]);
    }
  }
  float m = -1e30f;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    float f = i / 4 * 16 + 4 * r + i % 4 < n ? a[i / 4][i % 4] * scale : -1e30f;
    a[i / 4][i % 4] = f;
    m = fmaxf(m, f);
  }
  mx[t] = m;
  __syncthreads();
  m = fmaxf(fmaxf(mx[h], mx[h + 16]), fmaxf(mx[h + 32], mx[h + 48]));
  I prob[4];
  float z = 0;
#pragma unroll
  for (int s = 0; s < 4; s++) {
    alignas(8) B f[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float u = expf(a[s][j] - m);
      z += u;
      f[j] = __float2bfloat16(u);
    }
    prob[s] = Load4(f);
  }
  __syncthreads();
  mx[t] = z;
  __syncthreads();
  z = mx[h] + mx[h + 16] + mx[h + 32] + mx[h + 48];
  int row = (b * 128 + p) * 8 + h;
  if (t < 8) lse[row] = m + logf(z);
#pragma unroll
  for (int d = 0; d < 8; d++) {
    F out = {};
#pragma unroll
    for (int s = 0; s < 4; s++) {
      alignas(8) B f[4];
#pragma unroll
      for (int j = 0; j < 4; j++) f[j] = vs[s * 4 + j][d];
      out = __builtin_htc_mma_16x16x16bf16(Load4(f), prob[s], out);
    }
    if (h < 8)
      *reinterpret_cast<F*>(partial + row * 128 + d * 16 + 4 * r) = out / z;
  }
}
__global__ void Combine(B* out, const int* length, const float* lse,
                        const float* partial) {
  constexpr int parts = 4;
  const int t = threadIdx.x, b = blockIdx.y, h = blockIdx.x, d = t % 128,
            part = t / 128;
  const int n = (length[b] + 63) / 64;
  int row = b * 1024 + h;
  if (n <= 0) {
    if (part == 0) out[b * 1024 + h * 128 + d] = __float2bfloat16(0.f);
    return;
  }
  __shared__ float weights[128], high[4], norm[4], slice[parts][128];
  if (!part) {
    float v = d < n ? lse[row + d * 8] : -1e30f;
    float m = v;
#pragma unroll
    for (int k = 16; k; k /= 2)
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k, 32));
    if (!(d & 31)) high[d / 32] = m;
    weights[d] = v;
  }
  __syncthreads();
  if (!part) {
    const float m = fmaxf(fmaxf(high[0], high[1]), fmaxf(high[2], high[3]));
    float u = d < n ? expf(weights[d] - m) : 0;
    weights[d] = u;
#pragma unroll
    for (int k = 16; k; k /= 2) u += __shfl_xor_sync(0xffffffffu, u, k, 32);
    if (!(d & 31)) norm[d / 32] = u;
  }
  __syncthreads();
  float acc = 0.f;
#pragma unroll 8
  for (int i = part; i < n; i += parts)
    acc += partial[row * 128 + i * 1024 + d] * weights[i];
  slice[part][d] = acc;
  __syncthreads();
  if (!part) {
#pragma unroll
    for (int i = 1; i < parts; ++i) acc += slice[i][d];
    out[b * 1024 + h * 128 + (d % 16) * 8 + d / 16] =
        __float2bfloat16(acc / ((norm[0] + norm[1]) + (norm[2] + norm[3])));
  }
}
}  // namespace
}  // namespace infini::ops::mars_gqa
