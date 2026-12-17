#ifndef INFINI_OPS_MOORE_KV_COMPRESS_INFINILM_KERNEL_CUH_
#define INFINI_OPS_MOORE_KV_COMPRESS_INFINILM_KERNEL_CUH_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include "native/cuda/moore/caster.cuh"

namespace infini::ops {

namespace moore_kv_compress_detail {

template <int Ratio, typename OutT>
__device__ void CompressColumn(const float* kv, const float* scores,
                               const float* ape, int64_t start, size_t tokens,
                               size_t dim, size_t kv_stride,
                               size_t score_stride, float* kv_state,
                               float* score_state, OutT* out,
                               const int64_t* valid_tokens, size_t d,
                               int64_t* output_positions) {
  if (d >= dim) return;
  constexpr int halves = Ratio == 4 ? 2 : 1;
  constexpr int rows = Ratio * halves;
  const size_t width = dim * halves;
  if (valid_tokens && static_cast<size_t>(*valid_tokens) < tokens)
    tokens = *valid_tokens;
  if (!start)
    for (int i = 0; i < rows; ++i)
      for (int h = 0; h < halves; ++h) {
        kv_state[i * width + h * dim + d] = 0;
        score_state[i * width + h * dim + d] = -INFINITY;
      }
  size_t output_row = 0;
  for (size_t t = 0; t < tokens; ++t) {
    const int slot = (start + t) % Ratio;
    const int row = slot + (Ratio == 4 ? Ratio : 0);
    for (int h = 0; h < halves; ++h) {
      const size_t column = h * dim + d;
      kv_state[row * width + column] = kv[t * kv_stride + column];
      score_state[row * width + column] =
          scores[t * score_stride + column] + ape[slot * width + column];
    }
    if (slot != Ratio - 1) continue;
    float maximum = -INFINITY;
    for (int i = 0; i < rows; ++i) {
      const size_t column = (Ratio == 4 && i >= Ratio ? dim : 0) + d;
      maximum = fmaxf(maximum, score_state[i * width + column]);
    }
    float denominator = 0, value = 0;
    for (int i = 0; i < rows; ++i) {
      const size_t column = (Ratio == 4 && i >= Ratio ? dim : 0) + d;
      const float p = expf(score_state[i * width + column] - maximum);
      denominator += p;
      value += kv_state[i * width + column] * p;
    }
    if (!d && output_positions)
      output_positions[output_row] = start + t + 1 - Ratio;
    out[output_row++ * dim + d] =
        Caster<Device::Type::kMoore>::Cast<OutT>(value / denominator);
    if constexpr (Ratio == 4)
      for (int i = 0; i < Ratio; ++i)
        for (int h = 0; h < halves; ++h) {
          const size_t column = h * dim + d;
          kv_state[i * width + column] = kv_state[(Ratio + i) * width + column];
          score_state[i * width + column] =
              score_state[(Ratio + i) * width + column];
        }
  }
}

template <int Ratio, typename OutT>
__global__ void Compress(const float* kv, const float* scores, const float* ape,
                         int64_t start, size_t tokens, size_t dim,
                         size_t kv_stride, size_t score_stride, float* kv_state,
                         float* score_state, OutT* out,
                         const int64_t* valid_tokens,
                         int64_t* output_positions) {
  CompressColumn<Ratio>(kv, scores, ape, start, tokens, dim, kv_stride,
                        score_stride, kv_state, score_state, out, valid_tokens,
                        blockIdx.x * blockDim.x + threadIdx.x,
                        output_positions);
}

// Process up to two groups per request. Each warp owns one half-row of
// 32 columns, and the previous state is read before any group is replaced.
template <typename OutT>
__global__ void CompressShort(const float* kv, const float* scores,
                              const float* ape, const int32_t* starts,
                              const int32_t* slots, int64_t capacity,
                              size_t tokens, size_t dim, size_t kv_batch_stride,
                              size_t kv_stride, size_t score_batch_stride,
                              size_t score_stride, size_t state_stride,
                              size_t score_state_stride, float* kv_state,
                              float* score_state, OutT* out, int64_t* positions,
                              int64_t* cache_slots, int32_t* counts) {
  const size_t batch = blockIdx.y, d = blockIdx.x * 32 + threadIdx.x % 32;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = warp / 2, half = warp % 2;
  const int start = starts[batch], slot = slots[batch];
  const int offset = start % 4;
  const int count = slot < 0 ? 0 : (offset + tokens) / 4;
  const int maximum = (tokens + 3) / 4;
  const size_t width = dim * 2, col = half * dim + d;
  __shared__ float2 window[16][2][32];
  if (slot >= 0 && d < dim) {
    const auto index = row * width + col;
    if (row < 4 + offset || row >= 4 + offset + tokens) {
      window[row][half][lane] =
          start ? make_float2(kv_state[slot * state_stride + index],
                              score_state[slot * score_state_stride + index])
                : make_float2(0, -INFINITY);
    }
    if (row < tokens) {
      window[4 + offset + row][half][lane] = make_float2(
          kv[batch * kv_batch_stride + row * kv_stride + col],
          scores[batch * score_batch_stride + row * score_stride + col] +
              ape[((offset + row) % 4) * width + col]);
    }
  }
  __syncthreads();
  if (d >= dim) return;
  if (slot >= 0) {
    const int partial = (offset + tokens) % 4;
    const int source = 4 * count + row % 4 +
                       (row >= 4 && (!count || row % 4 < partial) ? 4 : 0);
    const auto entry = window[source][half][lane];
    kv_state[slot * state_stride + row * width + col] = entry.x;
    score_state[slot * score_state_stride + row * width + col] = entry.y;
  }
  if (warp >= maximum) return;
  const auto group = batch * maximum + warp;
  if (!d) {
    if (!warp) counts[batch] = count;
    positions[group] = warp < count ? (start / 4 + warp) * 4 : 0;
    cache_slots[group] = warp < count ? slot * capacity + start / 4 + warp : -1;
  }
  float pooled = 0;
  if (warp < count) {
    float maximum_score = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      maximum_score = fmaxf(maximum_score, window[warp * 4 + i][i / 4][lane].y);
    float denominator = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const auto entry = window[warp * 4 + i][i / 4][lane];
      const float p = expf(entry.y - maximum_score);
      denominator += p;
      pooled += entry.x * p;
    }
    pooled /= denominator;
  }
  out[group * dim + d] = Caster<Device::Type::kMoore>::Cast<OutT>(pooled);
}

template <int Ratio, typename OutT>
__global__ void CompressSlots(const float* kv, const float* scores,
                              const float* ape, const int32_t* starts,
                              const int32_t* slots, int64_t capacity,
                              size_t tokens, size_t dim, size_t kv_batch_stride,
                              size_t kv_stride, size_t score_batch_stride,
                              size_t score_stride, size_t state_stride,
                              size_t score_state_stride, float* kv_state,
                              float* score_state, OutT* out, int64_t* positions,
                              int64_t* cache_slots, int32_t* counts) {
  const size_t batch = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= dim) return;
  const auto start = starts[batch], slot = slots[batch];
  const size_t maximum = (tokens + Ratio - 1) / Ratio;
  auto* result = out + batch * maximum * dim;
  auto* pos = positions + batch * maximum;
  auto* indices = cache_slots + batch * maximum;
  const auto count = slot < 0 ? 0 : (start + tokens) / Ratio - start / Ratio;
  for (size_t i = 0; i < maximum; ++i) {
    result[i * dim + d] = Caster<Device::Type::kMoore>::Cast<OutT>(0.0f);
    if (!d) {
      pos[i] = 0;
      indices[i] = i < count ? slot * capacity + start / Ratio + i : -1;
    }
  }
  if (!d) counts[batch] = count;
  if (slot < 0) return;
  CompressColumn<Ratio>(
      kv + batch * kv_batch_stride, scores + batch * score_batch_stride, ape,
      start, tokens, dim, kv_stride, score_stride,
      kv_state + slot * state_stride, score_state + slot * score_state_stride,
      result, nullptr, d, pos);
}

struct Request {
  const float *kv, *scores;

  float *kv_state, *score_state;

  void* out;

  int64_t* output_positions;

  size_t tokens, kv_stride, score_stride;

  int64_t start;
};

struct Requests {
  Request rows[32];
};

template <int Ratio, typename OutT>
__global__ void CompressMany(Requests requests, const float* ape, size_t dim) {
  const auto r = requests.rows[blockIdx.y];
  if (r.tokens > 128) return;
  CompressColumn<Ratio>(
      r.kv, r.scores, ape, r.start, r.tokens, dim, r.kv_stride, r.score_stride,
      r.kv_state, r.score_state, static_cast<OutT*>(r.out), nullptr,
      blockIdx.x * blockDim.x + threadIdx.x, r.output_positions);
}
// Independent output groups use the same row order as Compress above.
// Prior partial groups are read before the separate final-state update.
template <int Ratio>
__device__ float2 PrefillValue(const float* kv, const float* scores,
                               const float* ape, const float* kv_state,
                               const float* score_state, int64_t start,
                               int64_t end, size_t dim, size_t kv_stride,
                               size_t score_stride, int row, size_t d) {
  constexpr int halves = Ratio == 4 ? 2 : 1;
  const size_t width = dim * halves;
  const int64_t position = end - Ratio * halves + row;
  const size_t column = (Ratio == 4 && row >= Ratio ? dim : 0) + d;
  if (position < 0) return make_float2(0, -INFINITY);
  const int slot = position % Ratio;
  if (position >= start) {
    return make_float2(kv[(position - start) * kv_stride + column],
                       scores[(position - start) * score_stride + column] +
                           ape[slot * width + column]);
  }
  const int state_row =
      slot + (Ratio == 4 && position / Ratio == start / Ratio ? Ratio : 0);
  return make_float2(kv_state[state_row * width + column],
                     score_state[state_row * width + column]);
}

template <int Ratio, typename OutT>
__device__ void PrefillColumn(const float* kv, const float* scores,
                              const float* ape, int64_t start, size_t dim,
                              size_t kv_stride, size_t score_stride,
                              const float* kv_state, const float* score_state,
                              OutT* out, int64_t* output_positions,
                              size_t group, size_t d) {
  if (d >= dim) return;
  constexpr int rows = Ratio * (Ratio == 4 ? 2 : 1);
  const int64_t end = (start / Ratio + group + 1) * Ratio;
  float maximum = -INFINITY;
  for (int i = 0; i < rows; ++i)
    maximum = fmaxf(maximum, PrefillValue<Ratio>(kv, scores, ape, kv_state,
                                                 score_state, start, end, dim,
                                                 kv_stride, score_stride, i, d)
                                 .y);
  float denominator = 0, value = 0;
  for (int i = 0; i < rows; ++i) {
    const auto entry =
        PrefillValue<Ratio>(kv, scores, ape, kv_state, score_state, start, end,
                            dim, kv_stride, score_stride, i, d);
    const float p = expf(entry.y - maximum);
    denominator += p;
    value += entry.x * p;
  }
  if (!d && output_positions) output_positions[group] = end - Ratio;
  out[group * dim + d] =
      Caster<Device::Type::kMoore>::Cast<OutT>(value / denominator);
}

template <int Ratio, typename OutT>
__global__ void Prefill(const float* kv, const float* scores, const float* ape,
                        int64_t start, size_t dim, size_t kv_stride,
                        size_t score_stride, const float* kv_state,
                        const float* score_state, OutT* out,
                        int64_t* output_positions) {
  PrefillColumn<Ratio>(kv, scores, ape, start, dim, kv_stride, score_stride,
                       kv_state, score_state, out, output_positions, blockIdx.x,
                       blockIdx.y * blockDim.x + threadIdx.x);
}

template <int Ratio, typename OutT>
__global__ void PrefillMany(Requests requests, const float* ape, size_t dim) {
  const auto r = requests.rows[blockIdx.z];
  if (r.tokens <= 128 ||
      blockIdx.x >= (r.start + r.tokens) / Ratio - r.start / Ratio)
    return;
  PrefillColumn<Ratio>(r.kv, r.scores, ape, r.start, dim, r.kv_stride,
                       r.score_stride, r.kv_state, r.score_state,
                       static_cast<OutT*>(r.out), r.output_positions,
                       blockIdx.x, blockIdx.y * blockDim.x + threadIdx.x);
}

template <int Ratio>
__device__ void FinishColumn(const float* kv, const float* scores,
                             const float* ape, int64_t start, size_t tokens,
                             size_t dim, size_t kv_stride, size_t score_stride,
                             float* kv_state, float* score_state,
                             size_t index) {
  constexpr int halves = Ratio == 4 ? 2 : 1;
  const size_t width = dim * halves;
  if (index >= Ratio * halves * width) return;
  const auto row = index / width, column = index % width;
  const int64_t end = start + tokens;
  const int slot = row % Ratio;
  int64_t position = (end / Ratio - 1) * Ratio + slot;
  if ((Ratio != 4 || row >= Ratio) && slot < end % Ratio) position += Ratio;
  kv_state[index] = kv[(position - start) * kv_stride + column];
  score_state[index] = scores[(position - start) * score_stride + column] +
                       ape[slot * width + column];
}

template <int Ratio>
__global__ void FinishPrefill(const float* kv, const float* scores,
                              const float* ape, int64_t start, size_t tokens,
                              size_t dim, size_t kv_stride, size_t score_stride,
                              float* kv_state, float* score_state) {
  FinishColumn<Ratio>(kv, scores, ape, start, tokens, dim, kv_stride,
                      score_stride, kv_state, score_state,
                      blockIdx.x * blockDim.x + threadIdx.x);
}

template <int Ratio>
__global__ void FinishMany(Requests requests, const float* ape, size_t dim) {
  const auto r = requests.rows[blockIdx.y];
  if (r.tokens <= 128) return;
  FinishColumn<Ratio>(r.kv, r.scores, ape, r.start, r.tokens, dim, r.kv_stride,
                      r.score_stride, r.kv_state, r.score_state,
                      blockIdx.x * blockDim.x + threadIdx.x);
}

}  // namespace moore_kv_compress_detail

}  // namespace infini::ops

#endif
