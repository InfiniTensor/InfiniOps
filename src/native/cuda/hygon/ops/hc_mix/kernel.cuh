#pragma once
#include <cub/block/block_reduce.cuh>

#include "native/cuda/hygon/caster.cuh"
namespace infini::ops::hc {
using Cast = Caster<Device::Type::kHygon>;
// Fixed reduction order independent of the number of rows in this batch.
template <int Threads>
__global__ void Project(const __nv_bfloat16* x, const float* weight, float* out,
                        int size, int k, float eps) {
  using Reduce = cub::BlockReduce<float, Threads>;
  __shared__ typename Reduce::TempStorage temp;
  auto row = blockIdx.x / k;
  auto col = blockIdx.x % k;
  x += int64_t(row) * size;
  weight += int64_t(col) * size;
  float sum = 0, dot = 0;
  for (int64_t i = threadIdx.x; i < size; i += Threads) {
    float a = Cast::Cast<float>(x[i]);
    dot += a * weight[i];
    sum += a * a;
  }
  float total = Reduce(temp).Sum(sum);
  __syncthreads();
  float proj = Reduce(temp).Sum(dot);
  if (!threadIdx.x) out[blockIdx.x] = proj * rsqrtf(total / size + eps);
}

// One lane per matrix entry. All reductions stay within the S*S sub-warp.
template <int S>
__global__ void Sinkhorn(float* mixes, const float* scale, const float* bias,
                         float eps, int iterations, int rows) {
  constexpr int group = S * S;
  int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  int t = idx % group;
  if (idx / group >= rows) return;
  float* a = mixes + (idx / group) * (group + 2 * S);
  if (t < 2 * S) {
    float x = a[t] * scale[t / S] + bias[t];
    float p = 1.f / (1.f + expf(-x));
    a[t] = t < S ? p + eps : 2.f * p;
  }
  int i = t + 2 * S;
  float v = a[i] * scale[2] + bias[i], peak = v;
#pragma unroll
  for (int d = 1; d < S; d *= 2) peak = fmaxf(peak, __shfl_xor(peak, d, group));
  v = expf(v - peak);
  for (int j = 0; j < iterations; j++) {
    float denom = v;
#pragma unroll
    for (int d = 1; d < S; d *= 2) denom += __shfl_xor(denom, d, group);
    v = j == 0 ? v / denom + eps : v / (denom + eps);
    denom = v;
#pragma unroll
    for (int d = S; d < group; d *= 2) denom += __shfl_xor(denom, d, group);
    v /= denom + eps;
  }
  a[i] = v;
}
}  // namespace infini::ops::hc
