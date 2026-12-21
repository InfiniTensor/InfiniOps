#pragma once
#include <cuda_runtime.h>

#include <cub/block/block_reduce.cuh>

#include "native/cuda/hygon/caster.cuh"
namespace infini::ops::engram_gate {
template <int Threads>
__global__ void Gate(const __nv_bfloat16* streams, const __nv_bfloat16* kv,
                     const float* weight, float eps, __nv_bfloat16* out,
                     int64_t n, int64_t copies, int64_t dim) {
  using Cast = Caster<Device::Type::kHygon>;
  using Reduce = cub::BlockReduce<float, Threads>;
  __shared__ typename Reduce::TempStorage tmp;
  __shared__ float gate;
  for (int64_t row = blockIdx.x; row < n; row += gridDim.x) {
    const auto x = streams + row * dim;
    const auto k = kv + (row + row / copies) * dim;
    const auto v = k + (copies - row % copies) * dim;
    const auto w = weight + (row % copies) * dim;
    float xx = 0, kk = 0, dot = 0;
    for (int64_t j = threadIdx.x; j < dim; j += Threads) {
      float a = Cast::Cast<float>(x[j]), b = Cast::Cast<float>(k[j]);
      xx += a * a;
      kk += b * b;
      dot += a * w[j] * b;
    }
    xx = Reduce(tmp).Sum(xx);
    __syncthreads();
    kk = Reduce(tmp).Sum(kk);
    __syncthreads();
    dot = Reduce(tmp).Sum(dot);
    if (!threadIdx.x) {
      float score = dot * rsqrtf(xx / dim + eps) * rsqrtf(kk / dim + eps) *
                    rsqrtf(float(dim));
      float z = copysignf(sqrtf(fmaxf(fabsf(score), 1e-6f)), score);
      gate = 1.f / (1.f + expf(-z));
    }
    __syncthreads();
    for (int64_t j = threadIdx.x; j < dim; j += Threads)
      out[row * dim + j] = Cast::Cast<__nv_bfloat16>(
          Cast::Cast<float>(x[j]) + gate * Cast::Cast<float>(v[j]));
    __syncthreads();
  }
}
}  // namespace infini::ops::engram_gate
