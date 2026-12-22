#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace infini::ops::hygon {
constexpr int attention_width = 128;
constexpr int attention_tile = 16;
constexpr int attention_dot_lanes = attention_width / attention_tile;

struct AttentionInput {
  const void *q, *k, *v;
  void *out;
  const int *q_offsets, *k_offsets_or_lengths, *page_table;
  std::int64_t q_row_stride, q_head_stride, o_row_stride, o_head_stride;
  std::int64_t k_block_stride, k_row_stride, k_head_stride;
  std::int64_t v_block_stride, v_row_stride, v_head_stride;
  std::int64_t table_row_stride;
  int query_rows, batches, query_heads, kv_heads;
  int max_k, dense_k_rows, physical_blocks, page_size, table_width;
  float scale;
  bool causal, decode;
};

template<class T> __device__ T attention_round(float value);
template<> __device__ inline __nv_bfloat16 attention_round(float value) {
  return __float2bfloat16_rn(value);
}
template<> __device__ inline __half attention_round(float value) {
  return __float2half_rn(value);
}

template<class T>
__global__ void attention_forward(AttentionInput args) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int dim = threadIdx.x;
  const int key_lane = dim % attention_dot_lanes;
  const int tile_key = dim / attention_dot_lanes;
  int sample = row;
  if (!args.decode) {
    int lo = 0;
    int hi = args.batches;
    while (lo + 1 < hi) {
      const int middle = lo + (hi - lo) / 2;
      if (args.q_offsets[middle] <= row) lo = middle;
      else hi = middle;
    }
    sample = lo;
  }
  const int q_start = args.decode ? row : args.q_offsets[sample];
  const int q_end = args.decode ? row + 1 : args.q_offsets[sample + 1];
  const int k_start = args.decode ? 0 : args.k_offsets_or_lengths[sample];
  const int k_end = args.k_offsets_or_lengths[sample + !args.decode];
  auto *out = static_cast<T *>(args.out) +
      row * args.o_row_stride + head * args.o_head_stride;
  if (q_start < 0 || q_end > args.query_rows || row < q_start || row >= q_end ||
      k_start < 0 || k_end < k_start || k_end - k_start > args.max_k ||
      (!args.page_table && k_end > args.dense_k_rows)) {
    out[dim] = attention_round<T>(NAN);
    return;
  }
  const int keys_available = k_end - k_start;
  // Align the causal mask at the last query/key pair so continuation
  // queries can use their existing cache.
  const int causal_limit = keys_available - (q_end - row - 1);
  const int key_count = args.causal ? causal_limit : keys_available;
  if (key_count <= 0) {
    out[dim] = attention_round<T>(0.0f);
    return;
  }
  const int kv_head = head / (args.query_heads / args.kv_heads);
  const auto *q = static_cast<const T *>(args.q) +
      row * args.q_row_stride + head * args.q_head_stride;
  const auto *key = static_cast<const T *>(args.k) + kv_head * args.k_head_stride;
  const auto *value = static_cast<const T *>(args.v) + kv_head * args.v_head_stride;
  float query_registers[attention_tile];
  #pragma unroll
  for (int i = 0; i < attention_tile; ++i)
    query_registers[i] = static_cast<float>(q[key_lane + i * attention_dot_lanes]);

  __shared__ float dots[attention_width];
  __shared__ float weights[attention_tile];
  __shared__ float previous_weight;
  __shared__ float denominator;
  __shared__ float maximum;
  __shared__ bool invalid_page;
  __shared__ std::int64_t value_offsets[attention_tile];
  if (!dim) {
    denominator = 0.0f;
    maximum = -INFINITY;
    invalid_page = false;
  }
  __syncthreads();
  float accumulator = 0.0f;
  for (std::int64_t first = 0; first < key_count; first += attention_tile) {
    const std::int64_t pos = first + tile_key;
    const int valid_slots = min(attention_tile, key_count - static_cast<int>(first));
    bool valid = pos < key_count;
    std::int64_t key_offset = 0;
    std::int64_t value_offset = 0;
    if (valid && args.page_table) {
      // Valid lanes have pos < key_count, so page arithmetic stays int32.
      const int page_pos = static_cast<int>(pos);
      const int column = page_pos / args.page_size;
      const int block = column < args.table_width
          ? args.page_table[sample * args.table_row_stride + column] : -1;
      valid = block >= 0 && block < args.physical_blocks;
      const int offset = page_pos % args.page_size;
      if (valid) {
        key_offset = block * args.k_block_stride + offset * args.k_row_stride;
        value_offset = block * args.v_block_stride + offset * args.v_row_stride;
      }
    } else if (valid) {
      key_offset = (k_start + pos) * args.k_row_stride;
      value_offset = (k_start + pos) * args.v_row_stride;
    }
    float dot = 0.0f;
    if (valid) {
      #pragma unroll
      for (int i = 0; i < attention_tile; ++i) {
        const int channel = key_lane + i * attention_dot_lanes;
        dot = fmaf(query_registers[i], static_cast<float>(key[key_offset + channel]), dot);
      }
    }
    dots[dim] = dot;
    if (key_lane == 0) {
      weights[tile_key] = valid ? 0.0f : -INFINITY;
      value_offsets[tile_key] = valid ? value_offset : -1;
    }
    __syncthreads();
    for (int step = attention_dot_lanes / 2; step; step /= 2) {
      if (key_lane < step) dots[dim] += dots[dim + step];
      __syncthreads();
    }
    if (!key_lane && valid) weights[tile_key] = dots[dim] * args.scale;
    __syncthreads();
    if (!dim) {
      float updated_max = maximum;
      for (int j = 0; j < valid_slots; ++j) {
        invalid_page = invalid_page || value_offsets[j] < 0;
        updated_max = fmaxf(updated_max, weights[j]);
      }
      if (!invalid_page) {
        previous_weight = expf(maximum - updated_max);
        denominator *= previous_weight;
        maximum = updated_max;
        for (int j = 0; j < valid_slots; ++j) {
          weights[j] = expf(weights[j] - updated_max);
          denominator += weights[j];
        }
      }
    }
    __syncthreads();
    if (invalid_page) {
      out[dim] = attention_round<T>(NAN);
      return;
    }
    accumulator *= previous_weight;
    for (int j = 0; j < valid_slots; ++j)
      accumulator = fmaf(weights[j], static_cast<float>(value[value_offsets[j] + dim]), accumulator);
    __syncthreads();
  }
  out[dim] = attention_round<T>(accumulator / denominator);
}

template<class T>
cudaError_t launch_attention(AttentionInput input, cudaStream_t stream) {
  if (!input.query_rows) return cudaSuccess;
  attention_forward<T><<<dim3(input.query_rows, input.query_heads), attention_width, 0, stream>>>(input);
  return cudaPeekAtLastError();
}
}  // namespace infini::ops::hygon
