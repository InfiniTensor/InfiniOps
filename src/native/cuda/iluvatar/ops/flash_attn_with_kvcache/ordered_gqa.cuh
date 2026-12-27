#pragma once

#include "native/cuda/iluvatar/ops/flash_attn_with_kvcache/split_bf16.cuh"

namespace infini::ops::flash_attn_with_kvcache_iluvatar_detail {

#if defined(__IXCC__) && __IVCORE_ARCH_LIST__ == 11
// Independent dot products can span the whole device. The softmax below
// keeps the same four or eight contiguous partitions and reduction order.
static __global__ void GqaScores(const __nv_bfloat162* q,
                                 const __nv_bfloat162* k, const int* table,
                                 const int* lengths, int capacity, float scale,
                                 float* scores) {
  const int length = min(*lengths, capacity);
  const int first = blockIdx.x * 8 + threadIdx.x / 32;
  if (first >= length) return;
  const int lane = threadIdx.x % 32;
  if (length <= 256) {
    // The fixed grid covers the entire first page in one pass.
    const int t = first;
    k += (size_t(table[0]) * 256 + t) * 64;
    v2bf16 b[2];
    __builtin_memcpy(b, k + lane * 2, sizeof(b));
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      v2bf16 a[2];
      __builtin_memcpy(a, q + h * 64 + lane * 2, sizeof(a));
      const float lo = __ivcorex_bfdot2(a[0], b[0], 0.f);
      const float dot = Sum32(__ivcorex_bfdot2(a[1], b[1], lo));
      if (!lane) scores[h * capacity + t] = dot * (scale * 1.4426950408889634f);
    }
    return;
  }

  // Each warp revisits the same four queries at every grid stride.
  float2 a[4], b[4];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    a[h] = __bfloat1622float2(q[h * 64 + lane]);
    b[h] = __bfloat1622float2(q[h * 64 + lane + 32]);
  }
  for (int t = first; t < length; t += gridDim.x * 8) {
    const size_t row = size_t(table[t / 256]) * 256 + t % 256;
    const auto* key = k + row * 64 + lane;
    const float2 u = __bfloat1622float2(key[0]);
    const float2 w = __bfloat1622float2(key[32]);
    // The two 64-element halves per head have eight independent Sum32
    // trees. Exchange half the partials at each of the first three levels.
    float part[8];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      part[h] = fmaf(a[h].x, u.x, a[h].y * u.y);
      part[h + 4] = fmaf(b[h].x, w.x, b[h].y * w.y);
    }
#pragma unroll
    for (int n = 4; n; n >>= 1) {
      const bool high = lane & (4 * n);
#pragma unroll
      for (int j = 0; j < n; ++j) {
        const float send = high ? part[j] : part[j + n];
        const float peer = __shfl_xor_sync(0xffffffff, send, 4 * n, 32);
        part[j] = high ? peer + part[j + n] : part[j] + peer;
      }
    }
    float sum = part[0];
    sum += __shfl_down_sync(0xffffffff, sum, 2, 4);
    sum += __shfl_down_sync(0xffffffff, sum, 1, 4);
    // Lanes 0, 4, 8, 12 own the low halves of the four heads.
    const float dot = sum + __shfl_xor_sync(0xffffffff, sum, 16, 32);
    if (lane < 16 && lane % 4 == 0)
      scores[(lane / 4) * capacity + t] = dot * (scale * 1.4426950408889634f);
  }
}

// Preserve the original page breaks even when a shard starts mid-page.
// Only its first page can have a short tile before the end of the shard.
template <int Parts>
struct GqaRange {
  int begin, end, first, count;
  __device__ GqaRange(int part, int length) {
    const int n = (length + Parts - 1) / Parts;
    begin = min(length, part * n);
    end = min(length, begin + n);
    first = min(end - begin, 256 - begin % 256);
    count = (first + 7) / 8 + (end - begin - first + 7) / 8;
  }
  __device__ int offset(int i) const {
    return begin + i * 8 - (i * 8 < first ? 0 : (-first & 7));
  }
};

constexpr int kGroup = 16;
// Each shard holds contiguous 128-column value rows followed by
// separate sum, scale and peak arrays. Keep its original workspace stride.
constexpr int kTileSize = 132;

// Two head groups share one value tile. The low eight lanes in each
// group retain the single-head max and sum trees for their eight scores.
constexpr int kTileHeads = 2;
constexpr int kHeadLanes = 32 / kTileHeads;

__device__ inline float HeadMax(float x) {
#pragma unroll
  for (int i = kHeadLanes / 2; i; i >>= 1)
    x = fmaxf(x, __shfl_down_sync(0xffffffff, x, i, kHeadLanes));
  return __shfl_sync(0xffffffff, x, 0, kHeadLanes);
}

// Each CTA processes kGroup consecutive tiles from the same shard.
template <int Parts>
static __global__ void GqaTiles(const float* scores, const __nv_bfloat162* v,
                                const int* table, const int* lengths,
                                int capacity, int stride, float* tiles) {
  const int first = blockIdx.y * kTileHeads;
  const GqaRange<Parts> range(first / 4, max(0, min(*lengths, capacity)));
  const int start = blockIdx.x * kGroup;
  if (start >= range.count) return;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int h = lane / kHeadLanes, col = lane % kHeadLanes;
  scores += (first % 4 + h) * capacity;
  const int i = start + warp;
  const int token = range.offset(i);
  const int n = min(8, min(range.end - token, 256 - token % 256));
  const float score = col < n ? scores[token + col] : -INFINITY;
  const float local = HeadMax(score);
  float prior = -INFINITY;
  for (int t = range.begin + warp * kHeadLanes + col; t < range.offset(start);
       t += kGroup * kHeadLanes)
    prior = fmaxf(prior, scores[t]);
  prior = HeadMax(prior);
  __shared__ float prefix[kTileHeads][kGroup], peaks[kTileHeads][kGroup];
  if (!col) {
    prefix[h][warp] = prior;
    peaks[h][warp] = local;
  }
  __syncthreads();
  if (i >= range.count) return;
  float prev = -INFINITY;
#pragma unroll
  for (int j = col; j < kGroup; j += kHeadLanes) {
    prev = fmaxf(prev, prefix[h][j]);
    if (j < warp) prev = fmaxf(prev, peaks[h][j]);
  }
  prev = HeadMax(prev);
  const float next = fmaxf(prev, local);
  const float weight = exp2f(score - next);
  float total = weight;
#pragma unroll
  for (int j = kHeadLanes / 2; j; j >>= 1)
    total += __shfl_down_sync(0xffffffff, total, j, kHeadLanes);
  tiles += first * stride * kTileSize;
  if (!col) {
    float* stats = tiles + h * stride * kTileSize + stride * 128;
    stats[i] = total;
    stats[stride + i] = exp2f(prev - next);
    stats[2 * stride + i] = next;
  }
  const auto* page = v + size_t(table[token / 256]) * 256 * 64;
  float tile[kTileHeads][4] = {};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < n) {
      const auto* ptr = page + (token % 256 + j) * 64 + lane;
      const float2 x = __bfloat1622float2(ptr[0]);
      const float2 y = __bfloat1622float2(ptr[32]);
#pragma unroll
      for (int r = 0; r < kTileHeads; ++r) {
        const float w = __shfl_sync(0xffffffff, weight, r * kHeadLanes + j, 32);
        tile[r][0] = fmaf(w, x.x, tile[r][0]);
        tile[r][1] = fmaf(w, x.y, tile[r][1]);
        tile[r][2] = fmaf(w, y.x, tile[r][2]);
        tile[r][3] = fmaf(w, y.y, tile[r][3]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kTileHeads; ++r) {
    float* out = tiles + r * stride * kTileSize + i * 128;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      out[2 * lane + (j / 2) * 64 + j % 2] = tile[r][j];
  }
}

template <int Parts>
static __global__ void GqaFold(const float* tiles, const int* lengths,
                               int capacity, int stride, float* acc,
                               float* maxima, float* sums) {
  const int idx = blockIdx.x, col = threadIdx.x;
  if (col > 128) return;
  const int length = max(0, min(*lengths, capacity));
  const GqaRange<Parts> range(idx / 4, length);
  tiles += idx * stride * kTileSize;
  const float* stats = tiles + stride * 128;
  const float* column = col < 128 ? tiles + col : stats;
  const int step = col < 128 ? 128 : 1;
  float value = 0.f;
#pragma unroll 16
  for (int i = 0; i < range.count; ++i)
    value = value * stats[stride + i] + column[i * step];
  if (col < 128) acc[idx * 128 + col] = value;
  if (col == 128) {
    maxima[idx] = range.count ? stats[2 * stride + range.count - 1]
                              : (length ? -INFINITY : 0.f);
    sums[idx] = value;
  }
}

// Merge one column per thread in split order,
// so adjacent threads read adjacent columns from each split.
template <int Parts>
static __global__ void GqaCombine(const float* acc, const float* peaks,
                                  const float* sums, __nv_bfloat16* out) {
  const int head = blockIdx.x, col = threadIdx.x;
  float peak = -INFINITY;
#pragma unroll
  for (int s = 0; s < Parts; ++s) peak = fmaxf(peak, peaks[s * 4 + head]);
  float total = 0.f, value = 0.f;
#pragma unroll
  for (int s = 0; s < Parts; ++s) {
    const int i = s * 4 + head;
    const float w = exp2f(peaks[i] - peak);
    if (sums[i] > 0.f) total += sums[i] * w;
    value += acc[i * 128 + col] * w;
  }
  out[head * 128 + col] = __float2bfloat16(value * (1.f / (total + 1.e-6f)));
}
#endif

}  // namespace infini::ops::flash_attn_with_kvcache_iluvatar_detail
