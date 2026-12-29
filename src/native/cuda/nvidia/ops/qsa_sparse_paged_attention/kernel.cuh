#pragma once

#include <cuda_bf16.h>

#include "native/cuda/ops/qsa_sparse_paged_attention/kernel.cuh"

namespace infini::ops::qsa_sparse_paged_attention {

using B = __nv_bfloat16;

inline constexpr int kWarps = 4;
inline constexpr int kMaxSplits = 64;

__global__ void merge(const float* partial, int splits, B* output);

#if __CUDA_ARCH__ >= 800

__device__ inline void mma(float* d, uint4 a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ inline uint4 load_tile(const B* ptr, bool trans) {
  uint4 a;
  unsigned addr = __cvta_generic_to_shared(ptr);
  if (trans)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
        : "r"(addr));
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                 : "r"(addr));
  return a;
}
#endif
// Each warp computes a 16-key x 8-head tile. Transposing V in shared
// memory lets the second MMA produce a 16-channel x 8-head output.
template <bool logical>
__global__ void tiled(const B* query, const B* key, const B* value,
                      const int* indices, float* partial,
                      LogicalPages pages = {}, B* out = nullptr) {
#if __CUDA_ARCH__ >= 800
  // Pad each row by one 16-byte vector to stagger shared-memory banks
  // across rows while preserving ldmatrix alignment.
  __shared__ __align__(16) B tile[kWarps][16][kHeadDim + 8];
  __shared__ __align__(16) B probs[kWarps][8][16];
  int w = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
  int split = blockIdx.y * kWarps + w, ns = logical ? 1 : gridDim.y * kWarps;
  int head = (blockIdx.x * gridDim.z + blockIdx.z) * 8;

  const int* row =
      indices + size_t(blockIdx.x) * (logical ? pages.width : kPackedWidth);
  int count = logical ? pages.width : row[kCountSlot];
  float acc[16][4] = {}, m[2] = {-INFINITY, -INFINITY}, sum[2] = {};
  uint2 q[16];
#pragma unroll
  for (int d = 0; d < 16; ++d) {
    auto p = reinterpret_cast<const unsigned*>(query + (head + r) * kHeadDim +
                                               d * 16 + c * 2);
    q[d] = {p[0], p[4]};
  }
  for (int j = split * 16; j < count; j += ns * 16) {
    float s[4] = {};
    // Broadcast page translations inside the warp, including padding masks.
    int slot = -1;
    if constexpr (logical) {
      if (lane < 16 && j + lane < count)
        slot = pages.resolve(blockIdx.x, row[j + lane]);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      int pos = logical ? __shfl_sync(0xffffffff, slot, i)
                        : physical(row, min(j + i, count - 1));
      reinterpret_cast<uint4*>(tile[w][i])[lane] =
          logical && pos < 0
              ? uint4{}
              : reinterpret_cast<const uint4*>(
                    key)[(size_t(pos) * gridDim.z + blockIdx.z) * 32 + lane];
    }
    __syncwarp();
#pragma unroll
    for (int d = 0; d < 16; ++d)
      mma(s, load_tile(tile[w][lane % 16] + d * 16 + lane / 16 * 8, false),
          q[d]);
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      int pos = logical ? __shfl_sync(0xffffffff, slot, i)
                        : physical(row, min(j + i, count - 1));
      reinterpret_cast<uint4*>(tile[w][i])[lane] =
          logical && pos < 0
              ? uint4{}
              : reinterpret_cast<const uint4*>(
                    value)[(size_t(pos) * gridDim.z + blockIdx.z) * 32 + lane];
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float a =
          (logical ? __shfl_sync(0xffffffff, slot, r) >= 0 : j + r < count)
              ? s[h] * .0625f
              : -INFINITY;
      float b = (logical ? __shfl_sync(0xffffffff, slot, r + 8) >= 0
                         : j + r + 8 < count)
                    ? s[h + 2] * .0625f
                    : -INFINITY;
      float mx = fmaxf(m[h], fmaxf(a, b));
      for (int d = 4; d <= 16; d *= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
      if constexpr (logical) {
        if (mx == -INFINITY) mx = -1.0e20f;
      }
      float scale = __expf(m[h] - mx);
      m[h] = mx;
      a = __expf(a - mx);
      b = __expf(b - mx);
      probs[w][2 * c + h][r] = B(a);
      probs[w][2 * c + h][r + 8] = B(b);
      sum[h] = sum[h] * scale + a + b;
      for (int d = 0; d < 16; ++d) {
        acc[d][h] *= scale;
        acc[d][h + 2] *= scale;
      }
    }
    __syncwarp();
    auto p = reinterpret_cast<unsigned*>(probs[w][r]) + c;
    uint2 prob = {p[0], p[4]};
#pragma unroll
    for (int d = 0; d < 16; ++d)
      mma(acc[d],
          load_tile(
              tile[w][lane % 8 + lane / 16 * 8] + d * 16 + (lane / 8 % 2) * 8,
              true),
          prob);
    __syncwarp();
  }
  for (int h = 0; h < 2; ++h) {
    for (int d = 4; d <= 16; d *= 2)
      sum[h] += __shfl_xor_sync(0xffffffff, sum[h], d);
    if constexpr (logical) {
      B* dst = out + size_t(head + 2 * c + h) * kHeadDim;
      for (int d = 0; d < 16; ++d) {
        dst[d * 16 + r] = B(sum[h] > 0 ? acc[d][h] / sum[h] : 0.f);
        dst[d * 16 + r + 8] = B(sum[h] > 0 ? acc[d][h + 2] / sum[h] : 0.f);
      }
      continue;
    }
    float* p = partial + ((head + 2 * c + h) * ns + split) * kPartialWidth;
    if (!r) {
      p[kHeadDim] = m[h];
      p[kHeadDim + 1] = sum[h];
    }
    for (int d = 0; d < 16; ++d) {
      p[d * 16 + r] = acc[d][h];
      p[d * 16 + r + 8] = acc[d][h + 2];
    }
  }
#endif
}

}  // namespace infini::ops::qsa_sparse_paged_attention
