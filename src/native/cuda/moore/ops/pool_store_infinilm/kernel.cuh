#pragma once
#include "native/cuda/moore/mla_cache.cuh"
#include "native/cuda/moore/ops/block_quant/group.cuh"
#include "native/cuda/moore/ops/kv_compress_infinilm/kernel.cuh"
#include "native/cuda/moore/ops/rms_norm_rotary_infinilm/kernel.cuh"
namespace infini::ops::moore_kv_compress_detail {
using B = __mt_bfloat16;
struct PoolView {
  const float *kv, *scores, *ape;
  const void* weight;
  float *kv_state, *score_state;
  uint8_t* cache;
  float* scales;
  int64_t capacity;
  size_t step, kv_stride, score_stride, pages, page_size, pitch;
  float eps;
};
template <int Ratio, int Dim, typename T, int Threads>
__device__ __forceinline__ void PoolOne(PoolView view, int batch, int tokens,
                                        int start, int slot,
                                        const float* table) {
  if (slot < 0) return;
  const int d = threadIdx.x;

  auto* kv_state = view.kv_state + slot * view.kv_stride;
  auto* score_state = view.score_state + slot * view.score_stride;
  const auto* kv = view.kv + batch * tokens * view.step;
  const auto* scores = view.scores + batch * tokens * view.step;
  constexpr int width = Dim * (Ratio == 4 ? 2 : 1);
  const int offset = start % Ratio;
  __shared__ T pooled[Dim];
  __shared__ __align__(16) B row[Dim];
  __shared__ int64_t index;
  if (start && offset + tokens < Ratio) {
    // Most decode steps only append to the current partial group.
    for (int i = d; i < tokens * width; i += Threads) {
      const int t = i / width, col = i % width;
      const int dst = ((Ratio == 4 ? 4 : 0) + offset + t) * width + col;
      kv_state[dst] = kv[t * view.step + col];
      score_state[dst] =
          scores[t * view.step + col] + view.ape[(offset + t) * width + col];
    }
    return;
  }
  CompressColumn<Ratio>(kv, scores, view.ape, start, tokens, Dim, view.step,
                        view.step, kv_state, score_state, pooled, nullptr, d,
                        nullptr);
  if (offset + tokens < Ratio) return;
  const int64_t dst = slot * view.capacity + start / Ratio;
  if (dst < 0 || size_t(dst) >= view.pages * view.page_size) return;
  if (!d) index = dst;
  __syncthreads();
  moore_rms_norm_rotary_detail::NormalizeLocal<T, Dim, Threads>(
      pooled, static_cast<const T*>(view.weight), start - offset, table, 64,
      view.eps, row);
  __syncthreads();
  if constexpr (Dim == 128) {
    if (d < 32)
      moore_block_quant_detail::QuantizeGroup<B, 128>(
          row, view.cache + dst * 128, view.scales + dst, 1, 0);
  } else {
    if (d < 256)
      moore_mla_cache_detail::StoreRow(row, &index, view.pages, view.page_size,
                                       view.pitch, view.cache, 0);
  }
}
template <int Ratio, int Dim, typename T>
__global__ void PoolStore(PoolView v, const int* starts, const int* slots,
                          int tokens, const float* table) {
  const int b = blockIdx.x;
  PoolOne<Ratio, Dim, T, Dim>(v, b, tokens, starts[b], slots[b], table);
}
__global__ void PoolPair(PoolView main, PoolView idx, const int* starts,
                         const int* slots, int q, const float* table) {
  int b = blockIdx.x / 2;
  if (blockIdx.x % 2) {
    PoolOne<4, 128, float, 512>(idx, b, q, starts[b], slots[b], table);
  } else {
    PoolOne<4, 512, B, 512>(main, b, q, starts[b], slots[b], table);
  }
}
}  // namespace infini::ops::moore_kv_compress_detail
