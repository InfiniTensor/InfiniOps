#pragma once
#include <cuda_runtime.h>

#include <cub/block/block_reduce.cuh>

#include "native/cuda/hygon/caster.cuh"

namespace infini::ops::sparse_latent {
// A block consumes one query head. Tile over selected rows, keeping only
// O(D + tile) on-chip scratch even for long, sparse candidate lists.
template <int Items>
__global__ void Attend(const __nv_bfloat16* q, const __nv_bfloat16* kv,
                       const int* indices, const float* sink, float scale,
                       __nv_bfloat16* out, int heads, int width, int count,
                       int n) {
  using Cast = Caster<Device::Type::kHygon>;
  constexpr int threads = 256, lanes = 16, tile = threads / lanes;
  __shared__ float query[Items * threads];
  __shared__ float prob[tile];
  __shared__ int ids[tile];
  __shared__ float correction, denom, maximum;
  const int t = threadIdx.x;
  const int h = blockIdx.x % heads;
  const auto base = int64_t(blockIdx.x) * width;
  indices += int64_t(blockIdx.x / heads) * count;
  float value[Items] = {};
  for (int d = t; d < width; d += threads)
    query[d] = Cast::Cast<float>(q[base + d]);
  if (!t) {
    maximum = sink[h];
    denom = maximum == -INFINITY ? 0.f : 1.f;
  }
  __syncthreads();
  for (int64_t begin = 0; begin < count; begin += tile) {
    const int group = t / lanes;
    const auto col = begin + group;
    const int id = col < count ? indices[col] : -1;
    const bool valid = id >= 0 && id < n;
    float dot = 0;
    if (valid) {
      for (int d = t % lanes; d < width; d += lanes)
        dot += query[d] * Cast::Cast<float>(kv[int64_t(id) * width + d]);
    }
#pragma unroll
    for (int step = lanes / 2; step; step /= 2)
      dot += __shfl_xor(dot, step, lanes);
    if (!(t % lanes)) {
      prob[group] = valid ? scale * dot : -INFINITY;
      ids[group] = valid ? id : -1;
    }
    __syncthreads();
    if (t < tile) {
      float peak = prob[t];
#pragma unroll
      for (int step = tile / 2; step; step /= 2)
        peak = fmaxf(peak, __shfl_xor(peak, step, tile));
      peak = fmaxf(peak, maximum);
      const bool finite = isfinite(peak);
      const float w = finite ? expf(prob[t] - peak) : 0.f;
      prob[t] = w;
      float total = w;
#pragma unroll
      for (int step = tile / 2; step; step /= 2)
        total += __shfl_xor(total, step, tile);
      if (!t) {
        correction = finite ? expf(maximum - peak) : 1.f;
        maximum = peak;
        denom = denom * correction + total;
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j) {
      const int d = t + j * threads;
      if (d >= width) continue;
      float acc = value[j] * correction;
#pragma unroll
      for (int u = 0; u < tile; ++u)
        if (ids[u] >= 0)
          acc += prob[u] * Cast::Cast<float>(kv[int64_t(ids[u]) * width + d]);
      value[j] = acc;
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    const int d = t + j * threads;
    if (d < width)
      out[base + d] =
          Cast::Cast<__nv_bfloat16>(denom > 0 ? value[j] / denom : 0.f);
  }
}
// If the sparse list fits in LDS, keep all logits there. This avoids a
// block-wide normalization barrier and rescaling V for every small tile.
struct alignas(16) Pack {
  __nv_bfloat16 v[8];
};
constexpr int kMaxScores = 1024;
template <int Capacity>
__global__ void Buffered(const Pack* q, const Pack* kv, const int* indices,
                         const float* sink, float scale, Pack* out, int heads,
                         int packs, int count, int n) {
  using Cast = Caster<Device::Type::kHygon>;
  constexpr int threads = 256, lanes = 16;
  using Reduce = cub::BlockReduce<float, threads>;
  __shared__ typename Reduce::TempStorage tmp;
  __shared__ float logits[Capacity];
  __shared__ int rows[Capacity];
  __shared__ float peak, norm;
  const int t = threadIdx.x;
  const int h = blockIdx.x % heads;
  const auto base = int64_t(blockIdx.x) * packs;
  indices += int64_t(blockIdx.x / heads) * count;
  Pack query[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = t % lanes + j * lanes;
    if (d < packs) query[j] = q[base + d];
  }
  float top = sink[h];
  for (int tile = 0; tile < count; tile += threads / lanes) {
    const int i = tile + t / lanes;
    const int row = i < count ? indices[i] : -1;
    const bool live = row >= 0 && row < n;
    float dot = 0;
    if (live) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int d = t % lanes + j * lanes;
        if (d >= packs) continue;
        const Pack key = kv[int64_t(row) * packs + d];
#pragma unroll
        for (int e = 0; e < 8; ++e)
          dot += Cast::Cast<float>(key.v[e]) * Cast::Cast<float>(query[j].v[e]);
      }
    }
#pragma unroll
    for (int step = lanes / 2; step; step /= 2)
      dot += __shfl_xor(dot, step, lanes);
    if (!(t % lanes) && i < count) {
      rows[i] = live ? row : -1;
      logits[i] = live ? dot * scale : -INFINITY;
      top = fmaxf(top, logits[i]);
    }
  }
  const float best = Reduce(tmp).Reduce(top, cub::Max());
  if (!t) peak = best;
  __syncthreads();
  float mass = 0;
  for (int i = t; i < count; i += threads) {
    logits[i] = isfinite(peak) ? expf(logits[i] - peak) : 0.f;
    mass += logits[i];
  }
  const float total = Reduce(tmp).Sum(mass);
  if (!t) norm = total > 0 ? 1.f / (total + expf(sink[h] - peak)) : 0.f;
  __syncthreads();
  // Four independent partial sums per column avoid serializing all K reads.
  const int part = t / 64, d = t % 64;
  float acc[8] = {};
  if (d < packs) {
#pragma unroll 4
    for (int i = part; i < count; i += 4) {
      const int row = rows[i];
      if (row < 0) continue;
      Pack key = kv[int64_t(row) * packs + d];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc[j] += logits[i] * Cast::Cast<float>(key.v[j]);
    }
  }
  __shared__ float sums[3][8][64];
  if (part) {
#pragma unroll
    for (int j = 0; j < 8; ++j) sums[part - 1][j][d] = acc[j];
  }
  __syncthreads();
  if (!part && d < packs) {
    Pack result;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float sum = acc[j] + sums[0][j][d] + sums[1][j][d] + sums[2][j][d];
      result.v[j] = Cast::Cast<__nv_bfloat16>(sum * norm);
    }
    out[base + d] = result;
  }
}
}  // namespace infini::ops::sparse_latent
