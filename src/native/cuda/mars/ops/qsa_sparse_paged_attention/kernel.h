#ifndef INFINI_OPS_MARS_QSA_SPARSE_PAGED_ATTENTION_KERNEL_H_
#define INFINI_OPS_MARS_QSA_SPARSE_PAGED_ATTENTION_KERNEL_H_

#include <cmath>

#include "base/qsa_sparse_paged_attention.h"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {

// Each block owns one query head. The packed row ends with a count.
// Online softmax avoids materializing a [queries, heads, topk] score tensor.
namespace mars_qsa_attention {
using Bf = __hpcc_bfloat16;
template <bool Packed>
__device__ __forceinline__ void Load(const Bf* src, float* dst, int lane) {
  if constexpr (Packed) {
    uint4 data = reinterpret_cast<const uint4*>(src)[lane];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dst[i] = __bfloat162float(reinterpret_cast<const Bf*>(&data)[i]);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dst[i] = __bfloat162float(src[lane + 32 * i]);
  }
}

template <int Heads>
static __global__ void Grouped(const Bf* q, const Bf* k, const Bf* v,
                                 const int* ids, const int* table,
                                 const int* requests, const Bf* gate, Bf* out,
                                 int64_t heads, int64_t kv, int64_t width,
                                 int64_t pages, int64_t page_size,
                                 int64_t columns, int64_t batches, float* scratch) {
  constexpr bool Packed = true;
  const int64_t row = blockIdx.x;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t start = row * Heads * 256;
  const int64_t req = requests[row];
  ids += row * width;
  const int limit = ids[width - 1];

  // Eight warps partition the selected keys. Each lane keeps eight
  // components of its query and unnormalized value sum in registers.
  float query[Heads][8], partial[Heads][8] = {};
  float peak[Heads], sum[Heads] = {};
#pragma unroll
  for (int h = 0; h < Heads; ++h) {
    Load<true>(q + start + h * 256, query[h], lane);
    peak[h] = -INFINITY;
  }
  for (int j = warp; j < limit && j < width - 1; j += 8) {
    const int token = ids[j];
    if (token < 0 || req < 0 || req >= batches) continue;
    const int64_t col = Packed ? token >> 8 : token / page_size;
    if (col >= columns) continue;
    const int64_t page = table[req * columns + col];
    if (page < 0 || page >= pages) continue;
    const int64_t index = (page * 256 + (token & 255)) * 256;
    float key[8], value[8];
    Load<Packed>(k + index, key, lane);
    Load<Packed>(v + index, value, lane);
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
      float score = 0.f;
#pragma unroll
      for (int t = 0; t < 8; ++t)
        score += query[h][t] * key[t];
#pragma unroll
      for (int delta = 16; delta; delta >>= 1)
        score += __shfl_xor_sync(0xffffffffu, score, delta, 32);
      score *= 0.0625f;
      const float next = fmaxf(peak[h], score);
      const float a = expf(peak[h] - next), b = expf(score - next);
#pragma unroll
      for (int t = 0; t < 8; ++t)
        partial[h][t] = partial[h][t] * a + b * value[t];
      sum[h] = sum[h] * a + b;
      peak[h] = next;
    }
  }
  __shared__ float peaks[8], sums[8], values[8][256];
#pragma unroll
  for (int h = 0; h < Heads; ++h) {
    __syncthreads();
    const auto base = start + h * 256;
    if (lane == 0) {
      peaks[warp] = peak[h];
      sums[warp] = sum[h];
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) values[warp][Packed ? lane * 8 + t : lane + 32 * t] = partial[h][t];
    __syncthreads();

    float max_score = -INFINITY;
    for (int t = 0; t < 8; ++t) max_score = fmaxf(max_score, peaks[t]);
    float acc = 0.f;
    float denom = 0.f;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const float factor = sums[t] > 0.f ? expf(peaks[t] - max_score) : 0.f;
      denom += factor * sums[t];
      acc += factor * values[t][threadIdx.x];
    }
    const auto i = base + threadIdx.x;
    const Bf result = __float2bfloat16(denom > 0 ? acc / denom : 0.f);
    out[i] = __float2bfloat16(__bfloat162float(result) /
                              (1.f + expf(-__bfloat162float(gate[i]))));
  }
}
template <bool Split, bool Packed>
static __global__ void Attention(const Bf* q, const Bf* k, const Bf* v,
                                 const int* ids, const int* table,
                                 const int* requests, const Bf* gate, Bf* out,
                                 int64_t heads, int64_t kv, int64_t width,
                                 int64_t pages, int64_t page_size,
                                 int64_t columns, int64_t batches, float* scratch) {
  const int64_t row = blockIdx.x / heads;
  const int64_t head = blockIdx.x % heads;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t base = int64_t{blockIdx.x} * 256;
  const int64_t req = requests[row];
  ids += row * width;
  const int limit = ids[width - 1];

  // Eight warps partition the selected keys. Each lane keeps eight
  // components of its query and unnormalized value sum in registers.
  float query[8], partial[8] = {};
  Load<Packed>(q + base, query, lane);
  float peak = -INFINITY, sum = 0.f;
  for (int64_t j = warp + blockIdx.y * 8; j < limit && j < width - 1;
       j += 8 * gridDim.y) {
    const int token = ids[j];
    if (token < 0 || req < 0 || req >= batches) continue;
    const int64_t col = Packed ? token >> 8 : token / page_size;
    if (col >= columns) continue;
    const int64_t page = table[req * columns + col];
    if (page < 0 || page >= pages) continue;
    const int64_t index = Packed ? (page * 256 + (token & 255)) * 256 :
        ((page * page_size + token % page_size) * kv + head / (heads / kv)) * 256;
    float key[8], value[8];
    Load<Packed>(k + index, key, lane);
    Load<Packed>(v + index, value, lane);
    float score = 0.f;
#pragma unroll
    for (int t = 0; t < 8; ++t)
      score += query[t] * key[t];
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
      score += __shfl_xor_sync(0xffffffffu, score, delta, 32);
    score *= 0.0625f;
    const float next = fmaxf(peak, score);
    const float a = expf(peak - next), b = expf(score - next);
#pragma unroll
    for (int t = 0; t < 8; ++t)
      partial[t] = partial[t] * a + b * value[t];
    sum = sum * a + b;
    peak = next;
  }

  __shared__ float peaks[8], sums[8], values[8][256];
  if (lane == 0) {
    peaks[warp] = peak;
    sums[warp] = sum;
  }
#pragma unroll
  for (int t = 0; t < 8; ++t) values[warp][Packed ? lane * 8 + t : lane + 32 * t] = partial[t];
  __syncthreads();

  float max_score = -INFINITY;
  for (int t = 0; t < 8; ++t) max_score = fmaxf(max_score, peaks[t]);
  float acc = 0.f;
  sum = 0.f;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    const float factor = sums[t] > 0.f ? expf(peaks[t] - max_score) : 0.f;
    sum += factor * sums[t];
    acc += factor * values[t][threadIdx.x];
  }
  if constexpr (Split) {
    float* part = scratch + (int64_t{blockIdx.x} * gridDim.y + blockIdx.y) * 258;
    part[threadIdx.x] = acc;
    if (!threadIdx.x) {
      part[256] = max_score;
      part[257] = sum;
    }
    return;
  }
  const auto i = base + threadIdx.x;
  const Bf result = __float2bfloat16(sum > 0 ? acc / sum : 0.f);
  out[i] = __float2bfloat16(__bfloat162float(result) /
                            (1.f + expf(-__bfloat162float(gate[i]))));
}

// Reweight the partial numerators and denominators at the global maximum.
// Empty partitions contribute zero, including fully masked query rows.
static __global__ void Merge(const float* scratch, const Bf* gate, Bf* out,
                             int splits) {
  const auto* parts = scratch + int64_t{blockIdx.x} * splits * 258;
  __shared__ float factors[32], denom;
  const int d = threadIdx.x;
  if (d < 32) {
    const float peak = d < splits ? parts[d * 258 + 256] : -INFINITY;
    const float sum = d < splits ? parts[d * 258 + 257] : 0.f;
    float top = peak;
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
      top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, delta, 32));
    const float f = sum > 0.f ? expf(peak - top) : 0.f;
    factors[d] = f;
    float total = sum * f;
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
      total += __shfl_xor_sync(0xffffffffu, total, delta, 32);
    if (!d) denom = total;
  }
  __syncthreads();
  float acc = 0.f;
  for (int j = 0; j < splits; ++j)
    acc += parts[j * 258 + d] * factors[j];
  const auto i = int64_t{blockIdx.x} * 256 + d;
  const Bf value = __float2bfloat16(denom > 0.f ? acc / denom : 0.f);
  out[i] = __float2bfloat16(__bfloat162float(value) /
                            (1.f + expf(-__bfloat162float(gate[i]))));
}
}  // namespace mars_qsa_attention

template <>
class Operator<QsaSparsePagedAttention, Device::Type::kMars>
    : public QsaSparsePagedAttention {
 public:
  Operator(const Tensor q, const Tensor k, const Tensor v, const Tensor ids,
           const Tensor table, const Tensor owners, const Tensor gate,
           bool prefill, Tensor out)
      : QsaSparsePagedAttention(q, k, v, ids, table, owners, gate, prefill, out),
        rows_(q.numel() / 256),
        splits_(prefill || rows_ > 64 || !rows_
                    ? 1
                    : static_cast<int>(std::min<size_t>(32, 256 / rows_))) {}

  size_t workspace_size_in_bytes() const override {
    return splits_ > 1 ? rows_ * splits_ * 258 * sizeof(float) : 0;
  }
  bool capture_safe() const override { return true; }

  void operator()(const Tensor q, const Tensor k_cache, const Tensor v_cache,
                  const Tensor logical_indices, const Tensor block_table,
                  const Tensor token_to_req, const Tensor output_gate,
                  bool use_prefill_config, Tensor out) const override {
    const auto stream =
        static_cast<Runtime<Device::Type::kMars>::Stream>(stream_);
    using mars_qsa_attention::Bf;
    if (q.size(2) != 256 || q.numel() / 256 > INT_MAX)
      throw std::invalid_argument(
          "qsa_sparse_paged_attention: Mars requires head_dim=256");
    if (!q.numel()) return;
    if (use_prefill_config && q.size(0) >= 128 && q.size(1) == 4 &&
        k_cache.size(1) == 256 && k_cache.size(2) == 1 &&
        !((reinterpret_cast<uintptr_t>(q.data()) |
           reinterpret_cast<uintptr_t>(k_cache.data()) |
           reinterpret_cast<uintptr_t>(v_cache.data())) & 15)) {
      mars_qsa_attention::Grouped<4><<<q.size(0), 256, 0, stream>>>(
        static_cast<const Bf*>(q.data()),
        static_cast<const Bf*>(k_cache.data()),
        static_cast<const Bf*>(v_cache.data()),
        static_cast<const int*>(logical_indices.data()),
        static_cast<const int*>(block_table.data()),
        static_cast<const int*>(token_to_req.data()),
        static_cast<const Bf*>(output_gate.data()),
        static_cast<Bf*>(out.data()), q.size(1), k_cache.size(2),
        logical_indices.size(1), k_cache.size(0), k_cache.size(1),
        block_table.size(1), block_table.size(0),
        nullptr);
      return;
    }
    auto dispatch = [&](auto split, auto packed) {
      constexpr bool reduce = decltype(split)::value;
      dim3 grid(q.numel() / 256, reduce ? splits_ : 1);
      mars_qsa_attention::Attention<reduce, decltype(packed)::value><<<grid, 256, 0, stream>>>(
        static_cast<const Bf*>(q.data()),
        static_cast<const Bf*>(k_cache.data()),
        static_cast<const Bf*>(v_cache.data()),
        static_cast<const int*>(logical_indices.data()),
        static_cast<const int*>(block_table.data()),
        static_cast<const int*>(token_to_req.data()),
        static_cast<const Bf*>(output_gate.data()),
        static_cast<Bf*>(out.data()), q.size(1), k_cache.size(2),
        logical_indices.size(1), k_cache.size(0), k_cache.size(1),
        block_table.size(1), block_table.size(0),
        static_cast<float*>(workspace_));
    };
    auto launch = [&](auto split) {
      const auto ptr = reinterpret_cast<uintptr_t>(q.data()) |
                       reinterpret_cast<uintptr_t>(k_cache.data()) |
                       reinterpret_cast<uintptr_t>(v_cache.data());
      if (k_cache.size(1) == 256 && k_cache.size(2) == 1 && !(ptr & 15))
        dispatch(split, std::true_type{});
      else
        dispatch(split, std::false_type{});
    };
    if (splits_ > 1 && !use_prefill_config && workspace_ &&
        workspace_size_in_bytes_ >= workspace_size_in_bytes() &&
        rows_ == q.numel() / 256) {
      launch(std::true_type{});
      mars_qsa_attention::Merge<<<rows_, 256, 0, stream>>>(
          static_cast<const float*>(workspace_),
          static_cast<const Bf*>(output_gate.data()),
          static_cast<Bf*>(out.data()), splits_);
    } else {
      launch(std::false_type{});
    }
  }

 private:
  const size_t rows_;
  const int splits_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_QSA_SPARSE_PAGED_ATTENTION_KERNEL_H_
