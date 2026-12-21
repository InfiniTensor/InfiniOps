#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/ops/paged_index_scores/address.cuh"
namespace infini::ops::paged_index_scores {
using Cast = Caster<Device::Type::kHygon>;
using BF = __nv_bfloat16;
__device__ inline float Round(float v) {
  return Cast::Cast<float>(Cast::Cast<BF>(v));
}
// One CTA per (query, key). Decode the key once per lane, reduce heads
// on chip, and never construct the [tokens, heads, context] tensor.
static __global__ void Score(const BF* q, const BF* w, const uint8_t* keys,
                             const int* pages, const int* requests,
                             const int* lengths, const int* blocks, int size,
                             int block, float* out, int64_t n, int width,
                             int heads, int dim, int groups, int cols,
                             int pool) {
  constexpr int lanes = 16, threads = 128, parallel = threads / lanes;
  __shared__ float partial[parallel];
  int lane = threadIdx.x % lanes, subgroup = threadIdx.x / lanes;
  for (int64_t i = blockIdx.x; i < n; i += gridDim.x) {
    int r = i / width, j = i % width;
    int64_t p = j;
    if (blocks)
      p = int64_t(blocks[int64_t(r) * ((int64_t(width) + block - 1) / block) +
                         j / block]) *
              block +
          j % block;
    int row = paged_index::Physical(pages, groups, cols, size, pool,
                                    requests[r], lengths[r], p);
    if (row < 0) {
      if (!threadIdx.x) out[i] = -INFINITY;
      continue;
    }
    auto key = keys + int64_t(row) * (dim / 32 * 17);
    float total = 0;
    for (int64_t h = subgroup; h < heads; h += parallel) {
      auto x = q + (int64_t(r) * heads + h) * dim;
      float dot = 0;
      for (int64_t d = lane; d < dim; d += lanes) {
        int code = (key[d / 2] >> (4 * (d % 2))) & 15;
        int m = code & 7;
        float mag = m < 4 ? 0.5f * m : m < 6 ? float(m - 2) : float(2 * m - 8);
        float a = (code & 8 ? -mag : mag) *
                  __uint_as_float(unsigned(key[dim / 2 + d / 32]) << 23);
        dot += Cast::Cast<float>(x[d]) * a;
      }
      for (int s = lanes / 2; s; s /= 2) dot += __shfl_xor(dot, s, lanes);
      if (!lane)
        total += Round(fmaxf(0.f, Round(dot)) *
                       Cast::Cast<float>(w[int64_t(r) * heads + h]));
    }
    if (!lane) partial[subgroup] = total;
    __syncthreads();
    if (!threadIdx.x) {
      float sum = 0;
      for (int k = 0; k < parallel; ++k) sum += partial[k];
      out[i] = Round(sum);
    }
    __syncthreads();
  }
}
}  // namespace infini::ops::paged_index_scores
