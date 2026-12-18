#pragma once
#include <cuda_runtime.h>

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
}  // namespace infini::ops::sparse_latent
