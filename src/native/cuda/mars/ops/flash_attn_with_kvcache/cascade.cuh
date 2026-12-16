#pragma once

#include "native/cuda/mars/caster.cuh"

namespace infini::ops::mars_flash_attn {

// Remove only complete, physically identical pages. Leave at least one token
// per sequence for the tail. Tables may change on every graph replay.
__global__ void SplitPages(const int* table, const int* lengths, int batch,
                           int width, int* meta) {
  __shared__ int common;
  const int tid = threadIdx.x;
  if (!tid) common = width;
  __syncthreads();
  for (int i = tid; i < batch * width; i += blockDim.x) {
    const int row = i / width, page = i % width;
    if ((page + 1) * 256 >= lengths[row] || table[i] != table[page])
      atomicMin(&common, page);
  }
  __syncthreads();
  // HPCC requires a non-empty prefix. When there is no shared page, its
  // dummy result is discarded and the tail covers the full sequence.
  if (!tid) {
    meta[0] = common ? common * 256 : 1;
    meta[1] = common;
  }
  if (tid < batch) meta[64 + tid] = lengths[tid] - common * 256;
  for (int i = tid; i < batch * width; i += blockDim.x)
    meta[128 + i] = i % width + common < width ? table[i + common] : 0;
}

__global__ void MergePages(const int* meta, const float* prefix_lse,
                           const float* tail_lse, const __hpcc_bfloat16* prefix,
                           __hpcc_bfloat16* out, int batch, int heads) {
  if (!meta[1]) return;
  const int row = blockIdx.x, i = row * 128 + threadIdx.x;
  const float a = prefix_lse[(row % heads) * batch + row / heads];
  const float b = tail_lse[row];
  const float p = 1.f / (1.f + expf(b - a));
  out[i] = __float2bfloat16(p * __bfloat162float(prefix[i]) +
                            (1.f - p) * __bfloat162float(out[i]));
}

}  // namespace infini::ops::mars_flash_attn
