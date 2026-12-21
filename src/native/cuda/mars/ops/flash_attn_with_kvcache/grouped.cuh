#pragma once
#include <hcr/hc_runtime.h>

#include "native/cuda/mars/caster.cuh"
namespace infini::ops::mars_gqa {
namespace {
// A 64-lane wave computes one 64-token shard for all eight heads.
// The 16x16 BF16 MMA has 16 columns per wave and four rows per lane.
// Use columns 0..7 for heads and the other columns as register padding.
// Stage V transposed for the second MMA. Keep dot products and LSE in FP32.
using B = __hpcc_bfloat16;
using I = int __attribute__((ext_vector_type(2)));
using F = float __attribute__((ext_vector_type(4)));
__device__ I Load4(const B* x) { return *reinterpret_cast<const I*>(x); }
__global__ void Tile(const B* q, const B* k, const B* v, const int* length,
                     const int* pages, float* lse, float* partial, int64_t qs,
                     int pages_per_row, float scale) {
  int b = blockIdx.y, t = threadIdx.x, h = t % 16, r = t / 16, p = blockIdx.x;
  int base = p * 64, n = length[b] - base;
  if (n <= 0) return;
  int64_t kv = (pages[b * pages_per_row + p / 4] * 256LL + base % 256) * 128;
  __shared__ __align__(16) B vs[64][136];
  __shared__ float mx[64];
#pragma unroll
  for (int i = 0; i < 16; i++) {
    int j = t * 8 + i * 512;
    *reinterpret_cast<int4*>(&vs[j / 128][j % 128]) =
        j / 128 < n ? *reinterpret_cast<const int4*>(v + kv + j) : int4{};
  }
  I Q[8];
#pragma unroll
  for (int d = 0; d < 8; d++)
    Q[d] = Load4(q + b * qs + (h % 8) * 128 + d * 16 + r * 4);
  F a[4] = {};
#pragma unroll
  for (int d = 0; d < 8; d++) {
#pragma unroll
    for (int s = 0; s < 4; s++)
      a[s] = __builtin_htc_mma_16x16x16bf16(
          Load4(k + kv + (s * 16 + h) * 128 + d * 16 + r * 4), Q[d], a[s]);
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
      for (int j = 0; j < 4; j++) f[j] = vs[s * 16 + r * 4 + j][d * 16 + h];
      out = __builtin_htc_mma_16x16x16bf16(Load4(f), prob[s], out);
    }
    if (h < 8)
      *reinterpret_cast<F*>(partial + row * 128 + d * 16 + 4 * r) = out / z;
  }
}
__global__ void Combine(B* out, const int* length, float* lse, float* partial) {
  int t = threadIdx.x, b = blockIdx.y, h = blockIdx.x,
      n = (length[b] + 63) / 64;
  __shared__ float vals[128];
  __shared__ float weights[128];
  if (n <= 0) {
    out[b * 1024 + h * 128 + t] = __float2bfloat16(0.f);
    return;
  }
  int row = b * 1024 + h;
  float f = t < n ? lse[row + t * 8] : -1e30f;
  vals[t] = f;
  __syncthreads();
#pragma unroll
  for (int d = 64; d > 0; d /= 2) {
    if (t < d) vals[t] = fmaxf(vals[t], vals[t + d]);
    __syncthreads();
  }
  float u = t < n ? expf(f - vals[0]) : 0;
  __syncthreads();
  weights[t] = vals[t] = u;
  __syncthreads();
#pragma unroll
  for (int d = 64; d > 0; d /= 2) {
    if (t < d) vals[t] += vals[t + d];
    __syncthreads();
  }
  float acc = 0;
#pragma unroll 8
  for (int i = 0; i < n; i++)
    acc += partial[row * 128 + i * 1024 + t] * weights[i];
  out[b * 1024 + h * 128 + t] = __float2bfloat16(acc / vals[0]);
}
}  // namespace
}  // namespace infini::ops::mars_gqa
