#include <sqmma.h>

#include <cassert>
#include <cmath>
#include <cstdlib>

#include "../reshape_and_cache_flash/private_page.cuh"
#include "dispatcher.h"
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/ops/flash_attn_with_kvcache/paged.h"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/paged_attention_infinilm/kernel.cuh"

namespace infini::ops {
namespace {
using BF = __mt_bfloat16;

// A single 16x64 matrix tile covers all eight query heads sharing one KV head.
// FP32 softmax statistics are combined across 64-token partitions. Like flash
// attention, the probability tile is rounded to BF16 for the PV product.
namespace group_query {
__device__ __forceinline__ void* Swizzle(BF* p) {
  const auto addr = __cvta_generic_to_shared(p);
  return __cvta_shared_to_generic(addr ^ ((addr >> 4) & 0xf0));
}
// Interleave half pages from four requests. Adjacent CTAs stay on
// the same page while requests of different lengths can progress together.
constexpr unsigned kBatchGroup = 4;
constexpr unsigned kAdjacentSplits = 2;

__device__ __forceinline__ void LoadValueTile(BF (*tile)[64], const BF* v,
                                              int len, int r, int lane) {
  using Shared = __attribute__((address_space(3))) void*;
  using Global = __attribute__((address_space(1))) const void*;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int tok = r + 16 * j;
    const auto addr = __cvta_generic_to_shared(&tile[tok][lane * 8]);
    auto* dest = __cvta_shared_to_generic(addr ^ ((addr >> 3) & 0xe0));
    const int src = min(tok, len - 1);
    __musa_memcpy_g2s((Shared)dest, (Global)(v + src * 128 + lane * 8), 16,
                      128);
  }
}

__global__ void Compute(float* acc, float* mx, float* denom, const BF* q,
                        const BF* keys, const BF* values, const int* table,
                        const int* lens, float scale, int cols, int qs,
                        size_t ks, size_t vs, unsigned batches) {
  const unsigned batch =
      blockIdx.y * kBatchGroup + (blockIdx.x / kAdjacentSplits) % kBatchGroup;
  if (batch >= batches) return;
  const int s =
      blockIdx.x % kAdjacentSplits +
      (blockIdx.x / (kAdjacentSplits * kBatchGroup)) * kAdjacentSplits;
  const int len = min(64, lens[batch] - s * 64);
  if (len <= 0 || s / 4 >= cols) return;
  const int page = table[batch * cols + s / 4];
  const int t = threadIdx.x, r = t / 8, lane = t % 8;
  const int offset = s % 4 * 64 * 128;
  const BF* k = keys + page * ks + offset;
  const BF* v = values + page * vs + offset;
  __shared__ __align__(256) BF a[16][64];
  __shared__ __align__(256) BF b[64][64];
  namespace sq = mtmusa::sqmma;
  sq::sqmmadesc<sq::desc_a, BF> da;
  sq::sqmmadesc<sq::desc_b, BF> db;
  constexpr unsigned flags = (5u << 18) | (1u << 21);
  da.desc_ = (__cvta_generic_to_shared(a) & 0x3ffffu) | flags;
  db.desc_ = (__cvta_generic_to_shared(b) & 0x3ffffu) | flags;
  using Frag = sq::fragment<sq::accumulator, 16, 64, 64, float>;
  using Shared = __attribute__((address_space(3))) void*;
  using Global = __attribute__((address_space(1))) const void*;
  float scores[8] = {};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int dim = lane * 8 + i * 64;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int tok = r + 16 * j;
      auto* dest = Swizzle(&b[tok][lane * 8]);
      // In a partial split, masked lanes load the last valid row. Their
      // scores are still set to -infinity before the softmax. No load
      // touches uninitialized or out-of-page cache entries.
      const int src = min(tok, len - 1);
      __musa_memcpy_g2s((Shared)dest, (Global)(k + src * 128 + dim), 16, 128);
    }
    *static_cast<uint4*>(Swizzle(&a[r][lane * 8])) =
        *reinterpret_cast<const uint4*>(q + batch * qs + (r % 8) * 128 + dim);
    __musa_memcpy_g2s_wait();
    __syncthreads();
    Frag dot{};
    sq::mma_sync(dot, da, db, dot, sq::mem_row_major, sq::mem_col_major,
                 sq::positive, sq::positive, sq::init_none, false);
    __musa_tce_commit_group();
    __musa_tce_wait_group(0);
#pragma unroll
    for (int j = 0; j < 8; ++j) scores[j] += dot.x[j];
    __syncthreads();
  }
  float maximum = -INFINITY;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    scores[j] =
        lane + 8 * j < len ? scores[j] * (scale * 1.44269504089f) : -INFINITY;
    maximum = fmaxf(maximum, scores[j]);
  }
#pragma unroll
  for (int d = 4; d; d /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d, 8));
  // K is no longer needed. Overlap the first V read into its shared
  // tile with exponentiation, the row sum and the probability stores.
  LoadValueTile(b, v, len, r, lane);
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float val = exp2f(scores[j] - maximum);
    sum += val;
    *static_cast<BF*>(Swizzle(&a[r][lane + j * 8])) = __float2bfloat16_rn(val);
  }
#pragma unroll
  for (int d = 4; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d, 8);
  const int row = (batch * 8 + r) * 128 + s;
  if (r < 8 && !lane) {
    mx[row] = maximum;
    denom[row] = sum;
  }
  // Row-major V uses 32-byte swizzle groups. Each lane writes two
  // contiguous float4 vectors, undoing the lane permutation in Merge.
  db.desc_ = (__cvta_generic_to_shared(b) & 0x3ffffu) | (5u << 18) | (2u << 21);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (i == 1) LoadValueTile(b, v + 64, len, r, lane);
    __musa_memcpy_g2s_wait();
    __syncthreads();
    Frag dot{};
    sq::mma_sync(dot, da, db, dot, sq::mem_row_major, sq::mem_row_major,
                 sq::positive, sq::positive, sq::init_none, false);
    __musa_tce_commit_group();
    __musa_tce_wait_group(0);
    if (r < 8) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float4 v4{dot.x[4 * j], dot.x[4 * j + 1], dot.x[4 * j + 2],
                  dot.x[4 * j + 3]};
        *reinterpret_cast<float4*>(acc + row * 128 + i * 64 + lane * 4 +
                                   j * 32) = v4;
      }
    }
    if (i == 0) __syncthreads();
  }
}
__global__ void Merge(BF* out, const int* lens, const float* acc,
                      const float* mx, const float* sums, int cols, int os) {
  int t = threadIdx.x, lane = t % 32, b = blockIdx.y, h = blockIdx.x;
  int row = (b * 8 + h) * 128;
  int splits = min((lens[b] + 63) / 64, cols * 4);
  __shared__ float w[128], inv;
  if (t < 32) {
    float m = -INFINITY, x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[j] = lane + 32 * j < splits ? mx[row + lane + 32 * j] : -INFINITY;
      m = fmaxf(m, x[j]);
    }
#pragma unroll
    for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int s = lane + 32 * j;
      if (s < splits) {
        float z = exp2f(x[j] - m);
        w[s] = z;
        sum += z * sums[row + s];
      }
    }
#pragma unroll
    for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
    if (!lane) inv = sum > 0 ? 1.f / sum : 0.f;
  }
  __syncthreads();
  float value = 0;
  // Issue a group of independent reads before accumulating them in split
  // order. Keep the tail bounded for partially populated cache pages.
  constexpr int group = 16;
  int s = 0;
  for (; s + group <= splits; s += group) {
    float v[group], weight[group];
#pragma unroll
    for (int j = 0; j < group; ++j) {
      v[j] = acc[(row + s + j) * 128 + t];
      weight[j] = w[s + j];
    }
#pragma unroll
    for (int j = 0; j < group; ++j) value += v[j] * weight[j];
  }
#pragma unroll 8
  for (; s < splits; ++s) value += acc[(row + s) * 128 + t] * w[s];
  out[b * os + h * 128 + (t / 32) * 32 + (t / 4 % 8) + (t % 4) * 8] =
      __float2bfloat16_rn(value * inv);
}
}  // namespace group_query

// 8-head MHA, 128 dimensions per head. Each CTA reads one half-page
// for one head. A 16-lane group computes eight independent token scores
// using aligned BF16 vectors. Only FP32 partial results cross CTA boundaries.
namespace private_tiles {
struct alignas(16) Pack {
  BF x[8];
};

using moore_reshape_and_cache_flash_detail::GroupOffset;
using moore_reshape_and_cache_flash_detail::V;
__device__ __forceinline__ V un(unsigned x, unsigned y, unsigned z) {
  V r;
  r[0] = (x & 0x87ff87ffu);
  r[1] = (y & 0x87ff87ffu);
  r[2] = (z & 0x87ff87ffu);
  r[3] = ((x >> 11 & 0x000f000fu) | (y >> 7 & 0x00f000f0u) |
          (z >> 3 & 0x07000700u) | (z << 1 & 0x80008000u));
  return r;
}
// Each CTA consumes a whole 128-token tile or the raw append tail.
__global__ void Dot(float* acc, float* mx, float* den, const BF* q,
                    const V* packed, const unsigned char* meta,
                    const int* table, const int* lens, float scale, int cols,
                    int qs) {
  constexpr int Rows = 128, G = 16, N = 8, Parts = 64;
  int t = threadIdx.x, g = t / 16, l = t % 16;
  const int z = (blockIdx.x * 33) & 511;
  const int h = (z / 2) % 8, s = z % 2 + (z / 16) * 2, b = blockIdx.y;
  const int n = min(Rows, lens[b] - s * Rows);
  if (n <= 0 || s * Rows >= cols * 256) return;
  const int page = table[b * cols + s / 2];
  const Pack a = *reinterpret_cast<const Pack*>(q + b * qs + h * 128 + 8 * l);
  Pack keys[N], values[N];
  const int base = (page * 8 + h) * 64 + (s % 2) * 32 + (t / 32) * 4;
  constexpr int stride = 16;
  const int begin = g;
  V words[N / 2][4];
  unsigned flags =
      (*reinterpret_cast<const unsigned*>(meta + base)) >> ((t % 32) / 8);
  if (n < Rows) flags = 0x01010101;
#pragma unroll
  for (int i = 0; i < N / 2; i++) {
    const V* p = packed + GroupOffset(base + i) + t % 32;
#pragma unroll
    for (int j = 0; j < 3; j++) words[i][j] = p[64 * j];
    words[i][3] = p[((flags >> (8 * i)) & 1u) ? 192 : 128];
  }
#pragma unroll
  for (int i = 0; i < N / 2; i++) {
    V kv[4];
    if ((flags >> (8 * i)) & 1u) {
#pragma unroll
      for (int j = 0; j < 4; j++) kv[j] = words[i][j];
    } else {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        V u = un(words[i][0][j], words[i][1][j], words[i][2][j]);
        kv[0][j] = u[0] + 116 * 128u * 65537u;
        kv[1][j] = u[1] + 116 * 128u * 65537u;
        kv[2][j] = u[2] + 114 * 128u * 65537u;
        kv[3][j] = u[3] + 114 * 128u * 65537u;
      }
    }
    keys[2 * i] = *reinterpret_cast<Pack*>(&kv[0]);
    keys[2 * i + 1] = *reinterpret_cast<Pack*>(&kv[1]);
    values[2 * i] = *reinterpret_cast<Pack*>(&kv[2]);
    values[2 * i + 1] = *reinterpret_cast<Pack*>(&kv[3]);
  }
  float dot[N] = {};
#pragma unroll
  for (int i = 0; i < N; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      dot[i] += __bfloat162float(a.x[j]) * __bfloat162float(keys[i].x[j]);
  }
#pragma unroll
  for (int d = 8; d; d >>= 1) {
#pragma unroll
    for (int i = 0; i < N; ++i)
      dot[i] += __shfl_xor_sync(0xffffffff, dot[i], d, 16);
  }
  float m = -INFINITY;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    dot[i] =
        begin + i * stride < n ? dot[i] * (scale * 1.44269504089f) : -INFINITY;
    m = fmaxf(m, dot[i]);
  }
  __shared__ float part[G][128], maximum[G], sum[G];
  if (!l) maximum[g] = m;
  __syncthreads();
  // Replicate the 16-way maximum in each half warp. Every lane gets
  // the same scale without a shared broadcast or a second CTA barrier.
  float rowmax = maximum[l];
#pragma unroll
  for (int d = G / 2; d > 0; d /= 2)
    rowmax = fmaxf(rowmax, __shfl_xor_sync(0xffffffff, rowmax, d, G));
  float o[8] = {}, w = 0;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float p = exp2f(dot[i] - rowmax);
    w += p;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o[j] += p * __bfloat162float(values[i].x[j]);
    }
  }
  if (!l) sum[g] = w;
#pragma unroll
  for (int j = 0; j < 8; ++j) part[g][l * 8 + j] = o[j];
  __syncthreads();
  const int row = (b * 8 + h) * Parts + s;
  if (t < 128) {
    float value = 0;
#pragma unroll
    for (int i = 0; i < G; ++i) value += part[i][t];
    acc[row * 128 + t] = value;
  }
  if (t < 32) {
    float r = sum[t % G];
#pragma unroll
    for (int d = G / 2; d > 0; d /= 2)
      r += __shfl_xor_sync(0xffffffff, r, d, G);
    if (!t) {
      den[row] = r;
      mx[row] = rowmax;
    }
  }
}
}  // namespace private_tiles
namespace multi_head {
constexpr int kRows = 128;
constexpr int kParts = 64;
constexpr int kThreads = 256;
struct alignas(16) Pack {
  BF x[8];
};
constexpr unsigned kFullGrid = 8 * kParts;
template <unsigned Stride>
__global__ void Compute(float* acc, float* mx, float* den, const BF* q,
                        const BF* k, const BF* v, const int* table,
                        const int* lens, float scale, int cols, int qs) {
  constexpr int G = kThreads / 16, N = kRows / G;
  int t = threadIdx.x, g = t / 16, l = t % 16;
  // Odd strides permute the full power-of-two grid without changing
  // the split indices used by Merge or the reduction order.
  static_assert(Stride % 2 == 1 && (kFullGrid & (kFullGrid - 1)) == 0);
  const int z = Stride == 1 ? blockIdx.x : (blockIdx.x * Stride) % kFullGrid;
  const int h = (z / 2) % 8;
  const int s = z % 2 + (z / 16) * 2;
  const int b = blockIdx.y;
  const int n = min(kRows, lens[b] - s * kRows);
  if (n <= 0 || s * kRows >= cols * 256) return;
  int page = table[b * cols + s * kRows / 256];
  const int64_t offset = int64_t(page) * (256 * 1024) +
                         ((s * kRows) % 256) * 1024 + h * 128 + 8 * l;
  const Pack a = *reinterpret_cast<const Pack*>(q + b * qs + h * 128 + 8 * l);
  Pack keys[N], values[N];
#pragma unroll
  for (int i = 0; i < N; ++i) {
    int j = min(n - 1, g + i * G);
    keys[i] = *reinterpret_cast<const Pack*>(k + offset + j * 1024);
    values[i] = *reinterpret_cast<const Pack*>(v + offset + j * 1024);
  }
  float dot[N] = {};
#pragma unroll
  for (int i = 0; i < N; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      dot[i] += __bfloat162float(a.x[j]) * __bfloat162float(keys[i].x[j]);
  }
#pragma unroll
  for (int d = 8; d; d >>= 1) {
#pragma unroll
    for (int i = 0; i < N; ++i)
      dot[i] += __shfl_xor_sync(0xffffffff, dot[i], d, 16);
  }
  float m = -INFINITY;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    dot[i] = g + i * G < n ? dot[i] * (scale * 1.44269504089f) : -INFINITY;
    m = fmaxf(m, dot[i]);
  }
  __shared__ float part[G][128], maximum[G], sum[G], rowmax;
  if (!l) maximum[g] = m;
  __syncthreads();
  if (t < 32) {
    float r = maximum[t % G];
#pragma unroll
    for (int d = G / 2; d > 0; d /= 2)
      r = fmaxf(r, __shfl_xor_sync(0xffffffff, r, d, G));
    if (!t) rowmax = r;
  }
  __syncthreads();
  float o[8] = {}, w = 0;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float p = exp2f(dot[i] - rowmax);
    w += p;
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] += p * __bfloat162float(values[i].x[j]);
  }
  if (!l) sum[g] = w;
#pragma unroll
  for (int j = 0; j < 8; ++j) part[g][l * 8 + j] = o[j];
  __syncthreads();
  const int row = (b * 8 + h) * kParts + s;
  if (t < 128) {
    float value = 0;
#pragma unroll
    for (int i = 0; i < G; ++i) value += part[i][t];
    acc[row * 128 + t] = value;
  }
  if (t < 32) {
    float r = sum[t % G];
#pragma unroll
    for (int d = G / 2; d > 0; d /= 2)
      r += __shfl_xor_sync(0xffffffff, r, d, G);
    if (!t) {
      den[row] = r;
      mx[row] = rowmax;
    }
  }
}
__global__ void Merge(BF* out, const float* acc, const float* mx,
                      const float* den, const int* lens, int cols, int os) {
  const int t = threadIdx.x, b = blockIdx.y, h = blockIdx.x;
  int count = (min(cols * 256, lens[b]) + kRows - 1) / kRows;
  int base = (b * 8 + h) * kParts;
  __shared__ float w[kParts], inv;
  if (t < 32) {
    float m = -INFINITY, a[kParts / 32];
#pragma unroll
    for (int j = 0; j < kParts / 32; ++j) {
      int s = t + 32 * j;
      a[j] = s < count ? mx[base + s] : -INFINITY;
      m = fmaxf(m, a[j]);
    }
#pragma unroll
    for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    float v = 0;
#pragma unroll
    for (int j = 0; j < kParts / 32; ++j) {
      int s = t + 32 * j;
      if (s < count) {
        float z = exp2f(a[j] - m);
        w[s] = z;
        v += z * den[base + s];
      }
    }
#pragma unroll
    for (int d = 16; d; d /= 2) v += __shfl_xor_sync(0xffffffff, v, d);
    if (!t) inv = v > 0 ? 1.f / v : 0.f;
  }
  __syncthreads();
  float value = 0;
#pragma unroll 8
  for (int j = 0; j < count; ++j) value += w[j] * acc[(base + j) * 128 + t];
  out[b * os + h * 128 + t] = __float2bfloat16_rn(value * inv);
}
}  // namespace multi_head
}  // namespace

void Operator<FlashAttnWithKvcache, Device::Type::kMoore, 8>::operator()(
    const Tensor q, Tensor k_cache, Tensor v_cache,
    const std::optional<Tensor> k, const std::optional<Tensor> v,
    const std::optional<Tensor> rotary_cos,
    const std::optional<Tensor> rotary_sin, const int64_t cache_seqlens,
    const std::optional<Tensor> cache_batch_idx,
    const std::optional<Tensor> cache_leftpad,
    const std::optional<Tensor> block_table,
    const std::optional<Tensor> alibi_slopes,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool rotary_interleaved, const int64_t num_splits,
    const bool return_softmax_lse, Tensor out,
    std::optional<Tensor> softmax_lse) const {
  assert(false &&
         "Moore paged FlashAttnWithKvcache requires tensor cache_seqlens");
  (void)q;
  (void)k_cache;
  (void)v_cache;
  (void)k;
  (void)v;
  (void)rotary_cos;
  (void)rotary_sin;
  (void)cache_seqlens;
  (void)cache_batch_idx;
  (void)cache_leftpad;
  (void)block_table;
  (void)alibi_slopes;
  (void)softmax_scale;
  (void)causal;
  (void)window_size;
  (void)softcap;
  (void)rotary_interleaved;
  (void)num_splits;
  (void)return_softmax_lse;
  (void)out;
  (void)softmax_lse;
  std::abort();
}

void Operator<FlashAttnWithKvcache, Device::Type::kMoore, 8>::operator()(
    const Tensor q, Tensor k_cache, Tensor v_cache,
    const std::optional<Tensor> k, const std::optional<Tensor> v,
    const std::optional<Tensor> rotary_cos,
    const std::optional<Tensor> rotary_sin,
    const std::optional<Tensor> cache_seqlens,
    const std::optional<Tensor> cache_batch_idx,
    const std::optional<Tensor> cache_leftpad,
    const std::optional<Tensor> block_table,
    const std::optional<Tensor> alibi_slopes,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool rotary_interleaved, const int64_t num_splits,
    const bool return_softmax_lse, Tensor out,
    std::optional<Tensor> softmax_lse) const {
  assert(cache_seqlens.has_value() && block_table.has_value() &&
         "Moore FlashAttnWithKvcache requires paged tensor metadata");
  assert(!k.has_value() && !v.has_value() && !rotary_cos.has_value() &&
         !rotary_sin.has_value() && !cache_batch_idx.has_value() &&
         !cache_leftpad.has_value() &&
         "Moore FlashAttnWithKvcache supports read-only paged decode");
  assert(q_shape_[1] == 1 &&
         "Moore FlashAttnWithKvcache supports one decode token per batch");
  assert(causal && window_size[0] == -1 && window_size[1] == -1 &&
         softcap == 0.0 && num_splits == 0 &&
         "Moore FlashAttnWithKvcache supports global causal attention");
  assert(!return_softmax_lse && !softmax_lse.has_value() &&
         "Moore FlashAttnWithKvcache does not return softmax LSE");
  assert((head_size_ == 64 || head_size_ == 128) &&
         "Moore FlashAttnWithKvcache supports head sizes 64 and 128");
  assert((!alibi_slopes.has_value() || alibi_slopes_shape_.size() == 1) &&
         "Moore FlashAttnWithKvcache supports one-dimensional ALiBi slopes");

  (void)rotary_interleaved;

  using Backend = Runtime<Device::Type::kMoore>;
  using Index = int32_t;
  const auto stream = static_cast<Backend::Stream>(stream_ ? stream_ : 0);
  const dim3 grid(static_cast<unsigned>(q_shape_[2]),
                  static_cast<unsigned>(q_shape_[0]));
  const float scale = static_cast<float>(
      softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(head_size_))));

  DispatchFunc<ReducedFloatTypes, List<64, 128>>(
      {static_cast<int64_t>(q_dtype_), static_cast<int64_t>(head_size_)},
      [&](auto list_tag) {
        using TData = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
        constexpr int kHeadSize = ListGet<1>(list_tag);

        if constexpr (kHeadSize == 128) {
          if (workspace_ &&
              workspace_size_in_bytes_ >= workspace_size_in_bytes() &&
              q_strides_[2] == kHeadSize && out_strides_[2] == kHeadSize &&
              block_table_strides_[0] == block_table_shape_[1] &&
              cache_seqlens_strides_[0] == 1) {
            const int splits = SplitCount();
            const size_t rows = q_shape_[0] * q_shape_[2] * splits;
            auto* acc = static_cast<float*>(workspace_);
            auto* maxima = acc + rows * kHeadSize;
            auto* sums = maxima + rows;
            if (q_dtype_ == DataType::kBFloat16 && q_shape_[2] == 8 &&
                reinterpret_cast<uintptr_t>(acc) % 16 == 0 && !alibi_slopes &&
                k_cache_shape_[1] == 256 && k_cache_shape_[2] == 1 &&
                block_table_shape_[1] <= 32 && k_cache_strides_[1] == 128 &&
                v_cache_strides_[1] == 128 && q_strides_[0] % 8 == 0 &&
                k_cache_strides_[0] % 8 == 0 && v_cache_strides_[0] % 8 == 0 &&
                ((reinterpret_cast<uintptr_t>(q.data()) |
                  reinterpret_cast<uintptr_t>(k_cache.data()) |
                  reinterpret_cast<uintptr_t>(v_cache.data())) %
                     16 ==
                 0)) {
              constexpr auto group = group_query::kBatchGroup;
              const dim3 tiles(splits * group, (grid.y + group - 1) / group);
              group_query::Compute<<<tiles, 128, 0, stream>>>(
                  acc, maxima, sums, static_cast<const BF*>(q.data()),
                  static_cast<const BF*>(k_cache.data()),
                  static_cast<const BF*>(v_cache.data()),
                  static_cast<const Index*>(block_table->data()),
                  static_cast<const Index*>(cache_seqlens->data()), scale,
                  block_table_shape_[1], q_strides_[0], k_cache_strides_[0],
                  v_cache_strides_[0], grid.y);
              group_query::Merge<<<grid, 128, 0, stream>>>(
                  static_cast<BF*>(out.data()),
                  static_cast<const Index*>(cache_seqlens->data()), acc, maxima,
                  sums, block_table_shape_[1], out_strides_[0]);
              return;
            }
            if (q_dtype_ == DataType::kBFloat16 && q_shape_[2] == 8 &&
                !alibi_slopes && splits == multi_head::kParts &&
                k_cache_shape_[1] == 256 && k_cache_shape_[2] == 8 &&
                k_cache_strides_[0] == 256 * 1024 &&
                v_cache_strides_[0] == 256 * 1024 &&
                k_cache_strides_[1] == 1024 && v_cache_strides_[1] == 1024 &&
                k_cache_strides_[2] == 128 && v_cache_strides_[2] == 128 &&
                block_table_shape_[1] <= 32 && block_table_strides_[1] == 1 &&
                q_strides_[0] % 8 == 0 &&
                ((reinterpret_cast<uintptr_t>(q.data()) |
                  reinterpret_cast<uintptr_t>(k_cache.data()) |
                  reinterpret_cast<uintptr_t>(v_cache.data())) %
                     16 ==
                 0)) {
              if (dynamic_cast<const internal::PackedKvReadConfig*>(
                      config_ptr_.get())) {
                const int pages = k_cache_shape_[0] - 1;
                if (pages < 1 || pages > 1024 ||
                    static_cast<BF*>(v_cache.data()) !=
                        static_cast<BF*>(k_cache.data()) + (pages + 1) * 262144)
                  throw std::runtime_error(
                      "Invalid private paged attention memory");
                const auto* data =
                    static_cast<const private_tiles::V*>(k_cache.data());
                const auto* meta =
                    static_cast<const unsigned char*>(v_cache.data()) +
                    pages * 524288;
                int cols = block_table_shape_[1];
                private_tiles::Dot<<<dim3(512, grid.y), 256, 0, stream>>>(
                    acc, maxima, sums, static_cast<const BF*>(q.data()), data,
                    meta, static_cast<const Index*>(block_table->data()),
                    static_cast<const Index*>(cache_seqlens->data()), scale,
                    cols, q_strides_[0]);
                multi_head::Merge<<<grid, 128, 0, stream>>>(
                    static_cast<BF*>(out.data()), acc, maxima, sums,
                    static_cast<const Index*>(cache_seqlens->data()), cols,
                    out_strides_[0]);
                return;
              }
              // Each column covers two 128-token splits for all eight heads.
              const unsigned tiles =
                  block_table_shape_[1] == 16
                      ? multi_head::kFullGrid
                      : 16 * std::max<size_t>(1, block_table_shape_[1]);
              // Spread adjacent CTAs across heads and pages. Small batches
              // benefit from a wider spread on mp_31. Partial grids keep
              // their original order because their width can be arbitrary.
              auto compute = multi_head::Compute<1>;
              if (tiles == multi_head::kFullGrid) {
                compute = grid.y <= 4 ? multi_head::Compute<33>
                                      : multi_head::Compute<7>;
              }
              compute<<<dim3(tiles, grid.y), multi_head::kThreads, 0, stream>>>(
                  acc, maxima, sums, static_cast<const BF*>(q.data()),
                  static_cast<const BF*>(k_cache.data()),
                  static_cast<const BF*>(v_cache.data()),
                  static_cast<const Index*>(block_table->data()),
                  static_cast<const Index*>(cache_seqlens->data()), scale,
                  block_table_shape_[1], q_strides_[0]);
              multi_head::Merge<<<grid, 128, 0, stream>>>(
                  static_cast<BF*>(out.data()), acc, maxima, sums,
                  static_cast<const Index*>(cache_seqlens->data()),
                  block_table_shape_[1], out_strides_[0]);
              return;
            }
            if (dynamic_cast<const internal::PackedKvReadConfig*>(
                    config_ptr_.get()))
              throw std::runtime_error(
                  "Private cache cannot use generic attention");
            PagedAttentionInfinilmSplitKvCtaKernel<Index, TData, kHeadSize>
                <<<dim3(grid.x, grid.y, splits), 64, 0, stream>>>(
                    acc, maxima, sums, static_cast<const TData*>(q.data()),
                    static_cast<const TData*>(k_cache.data()),
                    static_cast<const TData*>(v_cache.data()),
                    static_cast<const Index*>(block_table->data()),
                    static_cast<const Index*>(cache_seqlens->data()),
                    alibi_slopes
                        ? static_cast<const float*>(alibi_slopes->data())
                        : nullptr,
                    k_cache_shape_[2], scale, block_table_shape_[1],
                    k_cache_shape_[1], q_strides_[0], k_cache_strides_[0],
                    k_cache_strides_[1], k_cache_strides_[2],
                    v_cache_strides_[0], v_cache_strides_[1],
                    v_cache_strides_[2], splits);
            PagedAttentionInfinilmSplitKvCombineKernel<Backend::kDeviceType,
                                                       TData, kHeadSize>
                <<<grid, 32, 0, stream>>>(static_cast<TData*>(out.data()), acc,
                                          maxima, sums, splits,
                                          out_strides_[0]);
            return;
          }
        }
        PagedAttentionInfinilmDecodeWarpKernel<Index, TData, kHeadSize>
            <<<grid, 32, 0, stream>>>(
                reinterpret_cast<TData*>(out.data()),
                reinterpret_cast<const TData*>(q.data()),
                reinterpret_cast<const TData*>(k_cache.data()),
                reinterpret_cast<const TData*>(v_cache.data()),
                reinterpret_cast<const Index*>(block_table->data()),
                reinterpret_cast<const Index*>(cache_seqlens->data()),
                alibi_slopes.has_value()
                    ? reinterpret_cast<const float*>(alibi_slopes->data())
                    : nullptr,
                q_shape_[2], k_cache_shape_[2], scale, block_table_shape_[1],
                k_cache_shape_[1], k_cache_strides_[0], k_cache_strides_[2],
                k_cache_strides_[1], v_cache_strides_[0], v_cache_strides_[2],
                v_cache_strides_[1], q_strides_[0], q_strides_[2],
                out_strides_[0], out_strides_[2], block_table_strides_[0],
                cache_seqlens_strides_[0]);
      },
      "MooreFlashAttnWithKvcache");
}

}  // namespace infini::ops
