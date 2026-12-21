#pragma once
#include <musa_runtime.h>
#include <sqmma.h>

#include <type_traits>

#include "native/cuda/moore/caster.cuh"
namespace infini::ops {
namespace {
using BF = __mt_bfloat16;
// Process a compact expert interval in 16-row tiles. The final K panel can be
// partial (192-wide down projection), so zero both operands outside K.
template <int Split, bool Ends = false>
__global__ void ExpertInt8(const signed char* a, const signed char* w,
                           const float* sa, const float* sw, const int* offsets,
                           BF* out, int channels, int width, int rows,
                           int* partial = nullptr) {
  const int k = Split > 1 ? 4096 : width;
  const int n = Split > 1 ? 384 : channels;
  const int e = blockIdx.y;
  const int begin = Ends && !e ? 0 : offsets[e - int(Ends)],
            end = offsets[e + 1 - int(Ends)];
  if (begin < 0 || begin >= end || end > rows) return;
  const int tid = threadIdx.x, r = tid / 8,
            col = (Split > 1 ? blockIdx.x % 6 : blockIdx.x) * 64;
  const int split = Split > 1 ? blockIdx.x / 6 : 0;
  const int x = tid % 8 * 16;
  __shared__ __align__(256) signed char as[16][128];
  __shared__ __align__(256) signed char bs[64][128];
  namespace sq = mtmusa::sqmma;
  sq::sqmmadesc<sq::desc_a, signed char> da;
  sq::sqmmadesc<sq::desc_b, signed char> db;
  constexpr unsigned flags = (5u << 18) | (1u << 21);
  da.desc_ = (__cvta_generic_to_shared(as) & 0x3ffffu) | flags;
  db.desc_ = (__cvta_generic_to_shared(bs) & 0x3ffffu) | flags;
  using Shared = __attribute__((address_space(3))) void*;
  using Global = __attribute__((address_space(1))) const void*;
  for (int first = begin; first < end; first += 16) {
    int sum[8] = {};
    const int row = first + r;
#pragma unroll 1
    for (int i = split * (k / Split); i < (split + 1) * (k / Split); i += 128) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const auto addr = __cvta_generic_to_shared(&bs[r + 16 * j][x]);
        auto* dst = __cvta_shared_to_generic(addr ^ ((addr >> 4) & 0xf0));
        if (Split > 1 || x + i < k) {
          const auto src = w + (size_t(e) * n + col + r + 16 * j) * k + i + x;
          __musa_memcpy_g2s((Shared)dst, (Global)src, 16, 128);
        } else {
          *static_cast<uint4*>(dst) = uint4{};
        }
      }
      const auto addr = __cvta_generic_to_shared(&as[r][x]);
      *static_cast<uint4*>(
          __cvta_shared_to_generic(addr ^ ((addr >> 4) & 0xf0))) =
          (row < end && (Split > 1 || x + i < k))
              ? *reinterpret_cast<const uint4*>(a + row * k + i + x)
              : uint4{};
      __musa_memcpy_g2s_wait();
      __syncthreads();
      sq::fragment<sq::accumulator, 16, 64, 128, int> dot{};
      sq::mma_sync(dot, da, db, dot, sq::mem_row_major, sq::mem_col_major,
                   sq::positive, sq::positive, sq::init_none, false);
      __musa_tce_commit_group();
      __musa_tce_wait_group(0);
#pragma unroll
      for (int j = 0; j < 8; ++j) sum[j] += dot.x[j];
      __syncthreads();
    }
    if (row < end) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int c = col + tid % 8 + (j % 2) * 8 + (j / 2) * 16;
        if constexpr (Split > 1)
          partial[(row * Split + split) * n + c] = sum[j];
        else
          out[row * n + c] =
              __float2bfloat16_rn(sum[j] * sa[row] * sw[e * n + c]);
      }
    }
  }
}
// Load the 192-channel down projection in a single pass. Both SQMMA
// descriptors keep a 128-byte stride. The second reads just 64 bytes.
template <bool Ends = false>
__global__ void Down192(const signed char* a, const signed char* w,
                        const float* sa, const float* sw, const int* o, BF* out,
                        int rows) {
  int e = blockIdx.y, begin = Ends && !e ? 0 : o[e - int(Ends)],
      end = o[e + 1 - int(Ends)];
  if (begin < 0 || begin >= end || end > rows) return;
  int tid = threadIdx.x, r = tid / 8, x = tid % 8 * 16, col = blockIdx.x * 64;
  __shared__ __align__(256) signed char as[2][16][128], bs[2][64][128];
  namespace sq = mtmusa::sqmma;
  sq::sqmmadesc<sq::desc_a, signed char> da[2];
  sq::sqmmadesc<sq::desc_b, signed char> db[2];
  constexpr unsigned flags = (5u << 18) | (1u << 21);
  using Shared = __attribute__((address_space(3))) void*;
  using Global = __attribute__((address_space(1))) const void*;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    da[i].desc_ = (__cvta_generic_to_shared(as[i]) & 0x3ffffu) | flags;
    db[i].desc_ = (__cvta_generic_to_shared(bs[i]) & 0x3ffffu) | flags;
  }
  for (int first = begin; first < end; first += 16) {
#pragma unroll
    for (int side = 0; side < 2; side++) {
      int y = side ? tid / 4 : r, z = side ? tid % 4 * 16 : x;
#pragma unroll
      for (int j = 0; j < (side ? 2 : 4); j++) {
        int m = y + j * (side ? 32 : 16);
        auto bb = __cvta_generic_to_shared(&bs[side][m][z]);
        __musa_memcpy_g2s(
            (Shared)__cvta_shared_to_generic(bb ^ ((bb >> 4) & 0xf0)),
            (Global)(w + ((e * 4096 + col + m) * 192 + side * 128 + z)), 16,
            128);
      }
      if (y < 16) {
        auto aa = __cvta_generic_to_shared(&as[side][y][z]);
        auto* dst = __cvta_shared_to_generic(aa ^ ((aa >> 4) & 0xf0));
        const auto src = a + min(first + y, end - 1) * 192 + side * 128 + z;
        *static_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
      }
    }
    __musa_memcpy_g2s_wait();
    __syncthreads();
    sq::fragment<sq::accumulator, 16, 64, 128, int> big{};
    sq::fragment<sq::accumulator, 16, 64, 64, int> small{};
    sq::mma_sync(big, da[0], db[0], big, sq::mem_row_major, sq::mem_col_major,
                 sq::positive, sq::positive, sq::init_none, false);
    sq::mma_sync(small, da[1], db[1], small, sq::mem_row_major,
                 sq::mem_col_major, sq::positive, sq::positive, sq::init_none,
                 false);
    __musa_tce_commit_group();
    __musa_tce_wait_group(0);
    int row = first + r;
    if (row < end) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        int c = col + tid % 8 + 8 * j;
        out[row * 4096 + c] = __float2bfloat16_rn((big.x[j] + small.x[j]) *
                                                  sa[row] * sw[e * 4096 + c]);
      }
    }
    __syncthreads();
  }
}
// Apply scales only after the exact INT32 reduction.
template <int Split, bool Ends = false>
__global__ void Merge(const int* part, const float* sa, const float* sw,
                      const int* offsets, BF* out) {
  int row = blockIdx.x, c = threadIdx.x;
  if (row >= offsets[128 - int(Ends)]) return;
  int lo = 0;
#pragma unroll
  for (int step = 64; step; step /= 2)
    if (offsets[lo + step - int(Ends)] <= row) lo += step;
  int sum = 0;
#pragma unroll
  for (int i = 0; i < Split; i++) sum += part[(row * Split + i) * 384 + c];
  out[row * 384 + c] = __float2bfloat16_rn(sum * sa[row] * sw[lo * 384 + c]);
}
}  // namespace
}  // namespace infini::ops
