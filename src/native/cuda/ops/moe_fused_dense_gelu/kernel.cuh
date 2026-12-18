#ifndef INFINI_OPS_CUDA_MOE_FUSED_DENSE_GELU_KERNEL_CUH_
#define INFINI_OPS_CUDA_MOE_FUSED_DENSE_GELU_KERNEL_CUH_

#include <cmath>

#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {
namespace moe_fused_dense_gelu_detail {

// Computes the inclusive prefix sum of `counts[0..num_experts-1]`,
// storing the exclusive prefix in `offsets[0..num_experts-1]` and the
// total in `offsets[num_experts]`. Only one thread (thread 0) is used.
template <Device::Type kDev>
__global__ void ExclusivePrefixCountsKernel(const int* counts, int* offsets,
                                            int num_experts) {
  if (threadIdx.x == 0) {
    offsets[0] = 0;
    int sum = 0;
    for (int i = 0; i < num_experts; ++i) {
      sum += counts[i];
      offsets[i + 1] = sum;
    }
  }
}

// For each aligned block of `block_size` tokens, atomically adds `block_size`
// to the count of the expert that owns the block. Rows whose expert id is
// out of range (padding rows) are skipped. `num_tokens_post_padded` is read
// on the host before launch.
__global__ void CountAlignedExpertsKernel(const int* expert_ids,
                                          int num_tokens_post_padded,
                                          int* counts, int num_experts,
                                          int block_size) {
  int block = blockIdx.x * blockDim.x + threadIdx.x;
  int num_blocks = (num_tokens_post_padded + block_size - 1) / block_size;
  if (block >= num_blocks) {
    return;
  }
  int expert = expert_ids[block];
  if (expert >= 0 && expert < num_experts) {
    atomicAdd(counts + expert, block_size);
  }
}

// Gathers hidden states into a packed, expert-bucketed buffer. Each output
// row `row` maps to `pair = sorted_token_ids[row]`, and its hidden state is
// copied from the source token `pair / topk`. Rows pointing past the valid
// pair range (padding) are zero-filled.
template <Device::Type kDev, typename T>
__global__ void PackHiddenAlignedKernel(const T* hidden,
                                        const int* sorted_token_ids,
                                        int* output_permutation,
                                        T* packed_hidden, int pairs, int topk,
                                        int hidden_size,
                                        int max_num_tokens_padded) {
  int row = blockIdx.x;
  int tid = threadIdx.x;
  if (row >= max_num_tokens_padded) {
    return;
  }
  int pair = sorted_token_ids[row];
  if (pair >= 0 && pair < pairs) {
    if (tid == 0) {
      output_permutation[pair] = row;
    }
    int token = pair / topk;
    for (int h = tid; h < hidden_size; h += blockDim.x) {
      packed_hidden[static_cast<size_t>(row) * hidden_size + h] =
          hidden[static_cast<size_t>(token) * hidden_size + h];
    }
  } else {
    for (int h = tid; h < hidden_size; h += blockDim.x) {
      packed_hidden[static_cast<size_t>(row) * hidden_size + h] =
          Caster<kDev>::template Cast<T>(0.0f);
    }
  }
}

// Fills the packed gate_up / expert_out rows routed to `expert` with the
// per-expert bias rows, so GEMM with beta=1 incorporates the bias.
template <Device::Type kDev, typename T>
__global__ void FillPrefillBiasKernel(T* gate_up, T* expert_out, const T* bias1,
                                      const T* bias2, const int* counts,
                                      const int* offsets, int intermediate_size,
                                      int hidden_size) {
  const int expert = blockIdx.x;
  const int rows = counts[expert];
  const int offset = offsets[expert];
  const int gate_columns = intermediate_size * 2;
  if (bias1) {
    for (size_t i = threadIdx.x; i < static_cast<size_t>(rows) * gate_columns;
         i += blockDim.x) {
      gate_up[static_cast<size_t>(offset) * gate_columns + i] =
          bias1[static_cast<size_t>(expert) * gate_columns + i % gate_columns];
    }
  }
  if (bias2) {
    for (size_t i = threadIdx.x; i < static_cast<size_t>(rows) * hidden_size;
         i += blockDim.x) {
      expert_out[static_cast<size_t>(offset) * hidden_size + i] =
          bias2[static_cast<size_t>(expert) * hidden_size + i % hidden_size];
    }
  }
}

// GELU-tanh activation: out = up * gelu_tanh(gate).
template <Device::Type kDev, typename T>
__global__ void GeluTanhKernel(const T* gate_up, T* activated, int rows,
                               int intermediate_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * intermediate_size;
  if (idx >= total) {
    return;
  }
  int row = idx / intermediate_size;
  int col = idx - row * intermediate_size;
  const T* base = gate_up + static_cast<size_t>(row) * intermediate_size * 2;
  float gate = Caster<kDev>::template Cast<float>(base[col]);
  float up = Caster<kDev>::template Cast<float>(base[intermediate_size + col]);
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  float inner = kSqrt2OverPi * (gate + 0.044715f * gate * gate * gate);
  float gelu = 0.5f * gate * (1.0f + tanhf(inner));
  activated[idx] = Caster<kDev>::template Cast<T>(up * gelu);
}

// Scatters the weighted expert outputs back to the original token rows. For
// each token `token`, sums over its `topk` pairs, gathering rows through
// `output_permutation` and weighting by `topk_weights`.
template <Device::Type kDev, typename T>
__global__ void ApplyShuffleMulSumKernel(
    const T* __restrict__ expert_out, T* __restrict__ out,
    const int* __restrict__ output_permutation,
    const float* __restrict__ topk_weights, int num_tokens, int topk,
    int hidden_size) {
  int token = blockIdx.x;
  if (token >= num_tokens) {
    return;
  }

  for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) {
      int pair = token * topk + k;
      int src_row = output_permutation[pair];
      if (src_row >= 0) {
        sum += Caster<kDev>::template Cast<float>(
                   expert_out[static_cast<size_t>(src_row) * hidden_size + h]) *
               topk_weights[pair];
      }
    }
    out[static_cast<size_t>(token) * hidden_size + h] =
        Caster<kDev>::template Cast<T>(sum);
  }
}

// Decode fast path for small token counts: one warp per (token-expert pair,
// intermediate column) computes both gate and up dot products for one expert.
template <Device::Type kDev, typename T>
__global__ void DecodeGateUpGeluKernel(const T* __restrict__ hidden,
                                       const T* __restrict__ w13,
                                       const int* __restrict__ ids,
                                       T* __restrict__ activated,
                                       int num_tokens, int topk,
                                       int hidden_size, int intermediate_size,
                                       int num_experts) {
  const int lane = threadIdx.x & 31;
  const int idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int total_pairs = num_tokens * topk;
  const int total_cols = total_pairs * intermediate_size;
  if (idx >= total_cols) {
    return;
  }
  const int pair = idx / intermediate_size;
  const int j = idx - pair * intermediate_size;
  const int token = pair / topk;
  const int expert = ids[pair];
  const bool valid = expert >= 0 && expert < num_experts;
  const T* hptr = hidden + static_cast<size_t>(token) * hidden_size;
  const T* w_gate = nullptr;
  const T* w_up = nullptr;
  if (valid) {
    const size_t gate_row =
        static_cast<size_t>(expert) * (2 * intermediate_size) + j;
    const size_t up_row = gate_row + intermediate_size;
    w_gate = w13 + gate_row * hidden_size;
    w_up = w13 + up_row * hidden_size;
  }
  float sum_gate = 0.0f;
  float sum_up = 0.0f;
  if (valid) {
    for (int i = lane; i < hidden_size; i += 32) {
      const float h = Caster<kDev>::template Cast<float>(hptr[i]);
      sum_gate += h * Caster<kDev>::template Cast<float>(w_gate[i]);
      sum_up += h * Caster<kDev>::template Cast<float>(w_up[i]);
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_gate += __shfl_down_sync(0xffffffffu, sum_gate, offset);
    sum_up += __shfl_down_sync(0xffffffffu, sum_up, offset);
  }
  if (lane == 0) {
    const float gate = Caster<kDev>::template Cast<float>(
        Caster<kDev>::template Cast<T>(sum_gate));
    const float up = Caster<kDev>::template Cast<float>(
        Caster<kDev>::template Cast<T>(sum_up));
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (gate + 0.044715f * gate * gate * gate);
    const float gelu = 0.5f * gate * (1.0f + tanhf(inner));
    activated[static_cast<size_t>(pair) * intermediate_size + j] =
        Caster<kDev>::template Cast<T>(valid ? up * gelu : 0.0f);
  }
}

// Weighted down-projection for the decode fast path: one warp computes one
// output element across all top-k experts for a token.
template <Device::Type kDev, typename T>
__global__ void DecodeDownWeightedKernel(const T* __restrict__ activated,
                                         const T* __restrict__ w2,
                                         const float* __restrict__ weights,
                                         const int* __restrict__ ids,
                                         T* __restrict__ out,
                                         int num_tokens, int topk,
                                         int hidden_size, int intermediate_size,
                                         int num_experts) {
  const int lane = threadIdx.x & 31;
  const int idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (idx >= num_tokens * hidden_size) {
    return;
  }
  const int token = idx / hidden_size;
  const int h = idx - token * hidden_size;
  float total = 0.0f;
  for (int k = 0; k < topk; ++k) {
    const int pair = token * topk + k;
    const int expert = ids[pair];
    float local = 0.0f;
    if (expert >= 0 && expert < num_experts) {
      const T* w_row =
          w2 + (static_cast<size_t>(expert) * hidden_size + h) * intermediate_size;
      const T* a_row =
          activated + static_cast<size_t>(pair) * intermediate_size;
      for (int i = lane; i < intermediate_size; i += 32) {
        local += Caster<kDev>::template Cast<float>(w_row[i]) *
                 Caster<kDev>::template Cast<float>(a_row[i]);
      }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      local += __shfl_down_sync(0xffffffffu, local, offset);
    }
    if (lane == 0) {
      const float dot = Caster<kDev>::template Cast<float>(
          Caster<kDev>::template Cast<T>(local));
      total += dot * weights[pair];
    }
  }
  if (lane == 0) {
    out[static_cast<size_t>(token) * hidden_size + h] =
        Caster<kDev>::template Cast<T>(total);
  }
}

}  // namespace moe_fused_dense_gelu_detail
}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_MOE_FUSED_DENSE_GELU_KERNEL_CUH_
