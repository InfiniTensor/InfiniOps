#pragma once

#include "native/cuda/iluvatar/caster.cuh"

namespace infini::ops::flash_attn_with_kvcache_iluvatar_detail {

constexpr int kSplits = 128;
constexpr int kHeads = 8;

struct Partial {
  float acc[128];
  float peak, sum;
};

// The table can be much wider than the live sequence during graph replay.
// Round shards to whole tiles so no tile can straddle a 256-token page.
struct Plan {
  int length, shard, count;
  __device__ Plan(int raw, int capacity) {
    length = max(0, min(raw, capacity));
    shard = max(128, ((length + 8 * kSplits - 1) / (8 * kSplits)) * 8);
    count = (length + shard - 1) / shard;
  }
};

__device__ inline float Sum32(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x += __shfl_down_sync(0xffffffff, x, i, 32);
  return x;
}

__device__ inline float Max32(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1)
    x = fmaxf(x, __shfl_down_sync(0xffffffff, x, i, 32));
  return __shfl_sync(0xffffffff, x, 0, 32);
}

// Each logical warp owns one shard. Keep both 64-element halves in
// registers, reducing their dot products separately as in the CTA kernel.
static __global__ void Split(const __nv_bfloat162* q, const __nv_bfloat162* k,
                             const __nv_bfloat162* v, const int* table,
                             const int* lengths, int capacity, float scale,
                             Partial* partial) {
  const int h = blockIdx.x, lane = threadIdx.x % 32;
  const int s = blockIdx.y * 2 + threadIdx.x / 32;
  const Plan plan(*lengths, capacity);
  if (s >= plan.count) return;
  const int begin = s * plan.shard, end = min(begin + plan.shard, plan.length);
  const int d = h * 64 + lane;
  const float2 a = __bfloat1622float2(q[d]);
  const float2 b = __bfloat1622float2(q[d + 32]);
  float peak = -INFINITY, sum = 0.f;
  float acc[4] = {};
  for (int t = begin; t < end; t += 8) {
    const size_t row = size_t(table[t / 256]) * 256 + t % 256;
    const size_t base = row * kHeads * 64 + d;
    float score = -INFINITY;
    float tile[4] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float x = 0.f, y = 0.f;
      if (t + j < end) {
        const auto* ptr = k + base + j * kHeads * 64;
        const float2 u = __bfloat1622float2(ptr[0]);
        const float2 w = __bfloat1622float2(ptr[32]);
        x = fmaf(a.x, u.x, a.y * u.y);
        y = fmaf(b.x, w.x, b.y * w.y);
      }
      const float dot = Sum32(x) + Sum32(y);
      const float value = __shfl_sync(0xffffffff, dot, 0, 32);
      if (lane == j && t + j < end)
        score = value * (scale * 1.4426950408889634f);
    }
    const float next = fmaxf(peak, Max32(score));
    const float alpha = exp2f(peak - next);
    const float weight = exp2f(score - next);
    const float total = Sum32(weight);
    sum = sum * alpha + __shfl_sync(0xffffffff, total, 0, 32);
    peak = next;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (t + j < end) {
        const float w = __shfl_sync(0xffffffff, weight, j, 32);
        const auto* ptr = v + base + j * kHeads * 64;
        const float2 x = __bfloat1622float2(ptr[0]);
        const float2 y = __bfloat1622float2(ptr[32]);
        tile[0] = fmaf(w, x.x, tile[0]);
        tile[1] = fmaf(w, x.y, tile[1]);
        tile[2] = fmaf(w, y.x, tile[2]);
        tile[3] = fmaf(w, y.y, tile[3]);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + tile[i];
  }
  auto& p = partial[h * kSplits + s];
  if (!lane) {
    p.peak = peak;
    p.sum = sum;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) p.acc[2 * lane + (i / 2) * 64 + i % 2] = acc[i];
}

static __global__ void Combine(const Partial* partial, const int* lengths,
                               int capacity, __nv_bfloat16* out) {
  const int h = blockIdx.x, d = threadIdx.x, lane = d % 32;
  const int count = Plan(*lengths, capacity).count;
  partial += h * kSplits;
  __shared__ float weights[kSplits];
  float peak = -INFINITY;
  for (int s = lane; s < count; s += 32) peak = fmaxf(peak, partial[s].peak);
  peak = Max32(peak);
  float sum = 0.f;
  for (int s = lane; s < count; s += 32) {
    const float w = exp2f(partial[s].peak - peak);
    if (d < 32) weights[s] = w;
    sum += partial[s].sum * w;
  }
  sum = Sum32(sum);
  sum = __shfl_sync(0xffffffff, sum, 0, 32);
  __syncthreads();
  float acc = 0.f;
  for (int s = 0; s < count; ++s) acc += partial[s].acc[d] * weights[s];
  out[h * 128 + d] = __float2bfloat16(acc * (1.f / (sum + 1.e-6f)));
}

}  // namespace infini::ops::flash_attn_with_kvcache_iluvatar_detail
