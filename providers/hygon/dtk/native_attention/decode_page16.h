#pragma once
#include "tile_attention.h"

namespace infini::ops::hygon {

// One logical page per tile. Keep the same eight partial dot products,
// reduction tree, and ordered FP32 updates as attention_forward.
__global__ void decode_page16(AttentionInput a) {
  static_assert(attention_tile == 16 && attention_dot_lanes == 8);
  using T = __nv_bfloat16;
  const int row = blockIdx.x, head = blockIdx.y, dim = threadIdx.x;
  const int lane = dim % attention_dot_lanes, slot = dim / attention_dot_lanes;
  const int length = a.k_offsets_or_lengths[row];
  auto *out = static_cast<T *>(a.out) + row * a.o_row_stride + head * a.o_head_stride;
  if (length <= 0 || length > a.max_k) {
    out[dim] = attention_round<T>(length == 0 ? 0.f : NAN);
    return;
  }
  const auto *q = static_cast<const T *>(a.q) + row * a.q_row_stride + head * a.q_head_stride;
  const int kv = head / (a.query_heads / a.kv_heads);
  const auto *k = static_cast<const T *>(a.k) + kv * a.k_head_stride;
  const auto *v = static_cast<const T *>(a.v) + kv * a.v_head_stride;
  float query[attention_tile];
  #pragma unroll
  for (int i = 0; i < attention_tile; ++i)
    query[i] = float(q[lane + i * attention_dot_lanes]);

  __shared__ float scores[attention_tile], weights[attention_tile];
  float peak = -INFINITY, denom = 0.f, sum = 0.f;
  for (int first = 0; first < length; first += attention_tile) {
    const int column = first / attention_tile;
    const int block = column < a.table_width
        ? a.page_table[row * a.table_row_stride + column] : -1;
    if (block < 0 || block >= a.physical_blocks) {
      out[dim] = attention_round<T>(NAN);
      return;
    }
    const int count = min(attention_tile, length - first);
    const auto *values = v + block * a.v_block_stride + dim;
    float dot = 0.f;
    if (slot < count) {
      const auto *key = k + block * a.k_block_stride + slot * a.k_row_stride;
      #pragma unroll
      for (int i = 0; i < attention_tile; ++i)
        dot = fmaf(query[i], float(key[lane + i * attention_dot_lanes]), dot);
    }
    #pragma unroll
    for (int step = attention_dot_lanes / 2; step; step /= 2)
      dot += __shfl_down(dot, step, attention_dot_lanes);
    if (!lane) scores[slot] = slot < count ? dot * a.scale : -INFINITY;
    __syncthreads();

    // Broadcast reads of the small shared tile avoid a serial expf loop.
    float next = peak;
    #pragma unroll
    for (int i = 0; i < attention_tile; ++i)
      next = fmaxf(next, scores[i]);
    const float previous = expf(peak - next);
    if (dim < count) weights[dim] = expf(scores[dim] - next);
    __syncthreads();
    denom *= previous;
    sum *= previous;
    #pragma unroll
    for (int i = 0; i < attention_tile; ++i) {
      if (i < count) {
        denom += weights[i];
        sum = fmaf(weights[i], float(values[i * a.v_row_stride]), sum);
      }
    }
    peak = next;
    __syncthreads();
  }
  out[dim] = attention_round<T>(sum / denom);
}
} // namespace infini::ops::hygon
