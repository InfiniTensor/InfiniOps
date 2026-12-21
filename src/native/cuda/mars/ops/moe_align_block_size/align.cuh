#pragma once
#include "native/cuda/ops/moe_align_block_size/kernel.cuh"

namespace infini::ops::mars_moe {
namespace {
// One 256-thread block. Keep the stable ordering of the generic CUDA plan.
// Each mask records one expert's routes in a group of 32 consecutive slots.
__global__ void Align128(const int* ids, int* sorted, int* groups, int* total,
                         int pairs, int tile, int capacity, int group_count) {
  __shared__ int offsets[128];
  __shared__ unsigned bits[128][8];
  const int t = threadIdx.x;
  for (int i = t; i < capacity; i += 256) sorted[i] = pairs;
  for (int i = t; i < group_count; i += 256) groups[i] = -1;
  if (pairs <= 128 && tile == 16) {
    bits[t >> 2][t & 3] = 0;
    bits[64 + (t >> 2)][t & 3] = 0;
    __syncthreads();
    unsigned e = t < pairs ? ids[t] : 128;
    const unsigned bit = 1u << (t & 31);
    if (e < 128) atomicOr(&bits[e][t >> 5], bit);
    __syncthreads();
    // Four adjacent experts per lane. All slots, including padding, remain
    // stable.
    if (t < 32) {
      int n[4], sum = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int b = 4 * t + i;
        int count = __popc(bits[b][0]) + __popc(bits[b][1]) +
                    __popc(bits[b][2]) + __popc(bits[b][3]);
        n[i] = (count + 15) >> 4;
        sum += n[i];
      }
      int scan = sum;
#pragma unroll
      for (int j = 1; j <= 16; j *= 2) {
        int u = __shfl_up_sync(0xffffffffu, scan, j, 32);
        if (t >= j) scan += u;
      }
      if (t == 31) *total = scan * 16;
      int group = scan - sum;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        offsets[4 * t + i] = group * 16;
        for (int j = 0; j < n[i]; j++) groups[group++] = 4 * t + i;
      }
    }
    __syncthreads();
    if (e < 128) {
      int pos = offsets[e] + __popc(bits[e][t >> 5] & (bit - 1));
#pragma unroll
      for (int j = 0; j < 3; j++)
        if (j < (t >> 5)) pos += __popc(bits[e][j]);
      sorted[pos] = t;
    }
    return;
  }
  if (t < 128) offsets[t] = 0;
  __syncthreads();
  for (int i = t; i < pairs; i += 256) {
    const unsigned e = ids[i];
    if (e < 128) atomicAdd(offsets + e, 1);
  }
  __syncthreads();
  const int blocks = t < 128 ? (offsets[t] + tile - 1) / tile : 0;
  __syncthreads();
  if (t < 128) offsets[t] = blocks;
  __syncthreads();
#pragma unroll
  for (int d = 1; d < 128; d *= 2) {
    int v = (t < 128 && t >= d) ? offsets[t - d] : 0;
    __syncthreads();
    if (t < 128) offsets[t] += v;
    __syncthreads();
  }
  if (t < 128) {
    const int start = offsets[t] - blocks;
    if (t == 127) *total = offsets[t] * tile;
    offsets[t] = start * tile;
    for (int j = 0; j < blocks; ++j) groups[start + j] = t;
  }
  for (int base = 0; base < pairs; base += 256) {
    for (int j = t; j < 1024; j += 256) bits[j >> 3][j & 7] = 0;
    __syncthreads();
    const unsigned e = base + t < pairs ? ids[base + t] : 128;
    const unsigned bit = 1u << (t & 31);
    if (e < 128) atomicOr(&bits[e][t >> 5], bit);
    __syncthreads();
    if (e < 128) {
      int pos = offsets[e] + __popc(bits[e][t >> 5] & (bit - 1));
#pragma unroll
      for (int j = 0; j < 7; j++)
        if (j < (t >> 5)) pos += __popc(bits[e][j]);
      sorted[pos] = base + t;
    }
    if (base + 256 < pairs) {
      __syncthreads();
      if (t < 128) {
        int count = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) count += __popc(bits[t][j]);
        offsets[t] += count;
      }
      __syncthreads();
    }
  }
}
}  // namespace
}  // namespace infini::ops::mars_moe
