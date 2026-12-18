#pragma once
#include "native/cuda/hygon/caster.cuh"
namespace infini::ops::hc {
template <int S>
__global__ void Combine(const __nv_bfloat16* residual, const float* mixes,
                        const __nv_bfloat16* branch, __nv_bfloat16* out,
                        int width, int64_t size) {
  using Cast = Caster<Device::Type::kHygon>;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
       i += int64_t(gridDim.x) * blockDim.x) {
    int64_t row = i / width;
    auto base = row * S * width + i % width;
    const float* m = mixes + row * (S + 2) * S;
    float values[S];
#pragma unroll
    for (int j = 0; j < S; ++j)
      values[j] = Cast::Cast<float>(residual[base + j * width]);
    if (!branch) {
      float v = 0;
#pragma unroll
      for (int j = 0; j < S; ++j) v += m[j] * values[j];
      out[i] = Cast::Cast<__nv_bfloat16>(v);
    } else {
      float x = Cast::Cast<float>(branch[i]);
#pragma unroll
      for (int j = 0; j < S; ++j) {
        float v = 0;
#pragma unroll
        for (int h = 0; h < S; ++h) v += m[2 * S + h * S + j] * values[h];
        out[base + j * width] = Cast::Cast<__nv_bfloat16>(v + m[S + j] * x);
      }
    }
  }
}
}  // namespace infini::ops::hc
