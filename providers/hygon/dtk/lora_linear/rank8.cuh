#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace {
using BF = __nv_bfloat16;
struct alignas(16) Row {
  BF v[8];
};

// Keep increasing-K FP32 accumulation, including on cancellation. Neither
// the distribution of independent outputs nor alignment changes this order.
template<bool Packed>
__device__ Row load(const BF *p) {
  Row v;
  if constexpr (Packed)
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 16), 16);
  else
    __builtin_memcpy(&v, p, 16);
  return v;
}

template<bool Packed>
__global__ void down(const BF *x, const BF *a, BF *z, int f) {
  const BF *left = x + blockIdx.x * f, *right = a + threadIdx.x * f;
  float acc = 0;
#pragma unroll 4
  for (int k = 0; k < f; k += 8) {
    const auto u = load<Packed>(left + k), v = load<Packed>(right + k);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc = __builtin_fmaf(float(u.v[i]), float(v.v[i]), acc);
  }
  z[blockIdx.x * 8 + threadIdx.x] = BF(acc);
}

// Reuse the rank-eight coefficients for four tokens. Round the projection
// and the scaled delta separately, before the addition to the rounded base.
template<bool Packed>
__global__ void residual(const BF *z, const BF *weight, BF *out, int t, int width, float scale) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= width) return;
  const Row w = load<Packed>(weight + c * 8);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int r = blockIdx.y * 4 + j;
    if (r >= t) break;
    const auto v = load<Packed>(z + r * 8);
    float acc = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc = __builtin_fmaf(float(v.v[i]), float(w.v[i]), acc);
    const BF delta(scale * float(BF(acc)));
    const int index = r * width + c;
    out[index] = BF(float(out[index]) + float(delta));
  }
}

// F is a multiple of eight. Pair adjacent columns so each load of dz
// feeds two ordered dot products. Offset views still use scalar alignment.
template<bool Packed>
__global__ void input_gradient(const BF *dz, const BF *a, BF *dx, int t, int f) {
  const int c = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= f) return;
  struct alignas(4) Pair { BF x, y; };
  constexpr int alignment = Packed ? 4 : alignof(BF);
  Pair w[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    __builtin_memcpy(w + k, __builtin_assume_aligned(a + k * f + c, alignment), sizeof(Pair));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int r = blockIdx.y * 4 + j;
    if (r >= t) break;
    const auto z = load<true>(dz + r * 8);
    BF *out = dx + r * f + c;
    Pair base;
    __builtin_memcpy(&base, __builtin_assume_aligned(out, alignment), sizeof(Pair));
    float x = 0, y = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      x = __builtin_fmaf(float(z.v[k]), float(w[k].x), x);
      y = __builtin_fmaf(float(z.v[k]), float(w[k].y), y);
    }
    base.x = BF(float(base.x) + float(BF(x)));
    base.y = BF(float(base.y) + float(BF(y)));
    __builtin_memcpy(__builtin_assume_aligned(out, alignment), &base, sizeof(Pair));
  }
}

// One grid computes dz and db0. Recompute rounded dU in registers at both
// consumers so there is no token-by-hidden temporary or extra scaling pass.
template<bool Packed>
__global__ void gradients(const BF *dy, const BF *b, const BF *z, BF *dz, BF *db,
                          int t, int h, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int c = i % 8;
  const int row = i / 8;
  if (row < t) {
    float sum = 0;
    if constexpr (Packed) {
      // Eight adjacent dy values per transaction. Keep the FP32 dependency
      // chain across packets, with a separate BF16 rounding for each dU.
#pragma unroll 8
      for (int k = 0; k < h; k += 8) {
        const auto group = load<true>(dy + row * h + k);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const BF du(scale * float(group.v[j]));
          sum = __builtin_fmaf(float(du), float(b[(k + j) * 8 + c]), sum);
        }
      }
    } else {
#pragma unroll 8
      for (int k = 0; k < h; ++k) {
        const BF du(scale * float(dy[row * h + k]));
        sum = __builtin_fmaf(float(du), float(b[k * 8 + c]), sum);
      }
    }
    dz[i] = BF(sum);
  } else if (row < t + h) {
    float sum = 0;
#pragma unroll 8
    for (int k = 0; k < t; ++k) {
      const BF du(scale * float(dy[k * h + row - t]));
      sum = __builtin_fmaf(float(du), float(z[k * 8 + c]), sum);
    }
    db[i - t * 8] = BF(sum);
  }
}

__global__ void gradient_a(const BF *dz, const BF *x, BF *da, int t, int f) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= f) return;
  float sum = 0;
#pragma unroll 8
  for (int k = 0; k < t; ++k)
    sum = __builtin_fmaf(float(dz[k * 8 + blockIdx.y]), float(x[k * f + c]), sum);
  da[blockIdx.y * f + c] = BF(sum);
}

// A BLAS projection has already rounded its output. Preserve the separate
// scale boundary even when the residual nearly cancels the frozen base.
template<bool Add>
__global__ void scaled(const BF *src, BF *out, int n, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const BF delta(float(src[i]) * scale);
  if constexpr (Add)
    out[i] = BF(float(out[i]) + float(delta));
  else
    out[i] = delta;
}
} // namespace
