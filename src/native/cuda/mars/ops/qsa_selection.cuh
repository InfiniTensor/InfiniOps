#pragma once
#include <cmath>

#include "native/cuda/mars/caster.cuh"

namespace infini::ops::mars_qsa_select {
using Bf = __hpcc_bfloat16;

// Keep the best 512 candidates across tiles, breaking ties by logical index.
// The first tile also supports larger top-k when no merge is required.
static __global__ void Select(const Bf* q, const Bf* cache, const int* table,
                              const int* starts, const int* visible, int* out,
                              int64_t requests, int64_t length, int64_t pages,
                              int64_t page_size, int64_t columns, int64_t topk,
                              int64_t capacity) {
  const int64_t row = blockIdx.x;
  const int lane = threadIdx.x;
  int64_t req = 0;
  if (starts) {
    int64_t hi = requests;
    while (req < hi) {
      const auto mid = (req + hi) / 2;
      if (int64_t(starts[mid + 1]) - starts[0] <= row)
        req = mid + 1;
      else
        hi = mid;
    }
  } else {
    req = row / length;
  }
  const int64_t n = visible[row];
  if (n < 0 || n > capacity || req >= requests) {
    for (int i = lane; i < topk; i += blockDim.x) out[row * topk + i] = -1;
    return;
  }
  if (n <= topk) {
    for (int i = lane; i < topk; i += blockDim.x) out[row * topk + i] = i < n ? i : -1;
    return;
  }
  __shared__ float scores[1024];
  __shared__ int ids[1024];
  // Each 16-lane team reads a whole key with coalesced 16-byte loads.
  // The four query heads stay in registers across the selection tiles.
  float query[4][8];
  const int col = lane % 16;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      query[h][j] = __bfloat162float(q[row * 512 + h * 128 + col * 8 + j]);
  }
  for (int64_t base = 0; ; base += 512) {
    for (int i = lane / 16 + (base ? 512 : 0); i < 1024; i += blockDim.x / 16) {
      const int64_t idx = base + i;
      float total = -INFINITY;
      const int64_t page = idx < n ? table[req * columns + idx / page_size] : -1;
      if (page >= 0 && page < pages) {
        auto key = cache + (page * page_size + idx % page_size) * 128;
        float dot[4] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float x = __bfloat162float(key[col * 8 + j]);
#pragma unroll
          for (int h = 0; h < 4; ++h) dot[h] += x * query[h][j];
        }
        total = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
          for (int d = 8; d; d >>= 1)
            dot[h] += __shfl_xor_sync(0xffffu << (lane & 16), dot[h], d, 16);
          total += fmaxf(dot[h], 0.f);
        }
      }
      if (!col) {
        scores[i] = total;
        ids[i] = idx;
      }
    }
    __syncthreads();
    for (int size = 2; size <= 1024; size *= 2) {
      for (int step = size / 2; step; step /= 2) {
        for (int pair = lane; pair < 512; pair += blockDim.x) {
          const int i = 2 * pair - (pair & (step - 1));
          const int j = i + step;
          const bool before = scores[i] > scores[j] ||
                              (scores[i] == scores[j] && ids[i] < ids[j]);
          if (before == ((i & size) != 0)) {
            const float s = scores[i];
            const int id = ids[i];
            scores[i] = scores[j];
            ids[i] = ids[j];
            scores[j] = s;
            ids[j] = id;
          }
        }
        __syncthreads();
      }
    }
    if (base + 1024 >= n) break;
  }
  for (int i = lane; i < topk; i += blockDim.x)
    out[row * topk + i] = scores[i] == -INFINITY ? -1 : ids[i];
}
}  // namespace infini::ops::mars_qsa_select
