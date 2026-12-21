#include <sqmma.h>

#include <cassert>
#include <cmath>
#include <cstdlib>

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
