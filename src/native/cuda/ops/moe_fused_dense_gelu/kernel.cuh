#ifndef INFINI_OPS_CUDA_MOE_FUSED_DENSE_GELU_KERNEL_CUH_
#define INFINI_OPS_CUDA_MOE_FUSED_DENSE_GELU_KERNEL_CUH_

#include <cmath>
#include <cstdint>
#include <type_traits>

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

// Device-side variant reading `*num_tokens_post_padded_ptr` directly on GPU to
// eliminate the first blocking host-device synchronization during MoE prefill.
__global__ void CountAlignedExpertsDeviceKernel(
    const int* expert_ids, const int* num_tokens_post_padded_ptr, int* counts,
    int num_experts, int block_size, int max_blocks) {
  int block = blockIdx.x * blockDim.x + threadIdx.x;
  if (block >= max_blocks) {
    return;
  }
  int num_blocks = (*num_tokens_post_padded_ptr + block_size - 1) / block_size;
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

__device__ __forceinline__ float MoeDot8Bf16(const uint4 ua, const uint4 ub) {
  float s0 =
      fmaf(__uint_as_float(ua.x << 16), __uint_as_float(ub.x << 16), 0.0f);
  float s1 = fmaf(__uint_as_float(ua.x & 0xFFFF0000u),
                  __uint_as_float(ub.x & 0xFFFF0000u), 0.0f);
  s0 = fmaf(__uint_as_float(ua.y << 16), __uint_as_float(ub.y << 16), s0);
  s1 = fmaf(__uint_as_float(ua.y & 0xFFFF0000u),
            __uint_as_float(ub.y & 0xFFFF0000u), s1);
  s0 = fmaf(__uint_as_float(ua.z << 16), __uint_as_float(ub.z << 16), s0);
  s1 = fmaf(__uint_as_float(ua.z & 0xFFFF0000u),
            __uint_as_float(ub.z & 0xFFFF0000u), s1);
  s0 = fmaf(__uint_as_float(ua.w << 16), __uint_as_float(ub.w << 16), s0);
  s1 = fmaf(__uint_as_float(ua.w & 0xFFFF0000u),
            __uint_as_float(ub.w & 0xFFFF0000u), s1);
  return s0 + s1;
}

template <Device::Type kDev>
__device__ __forceinline__ float SubWarp32Sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    if constexpr (kDev == Device::Type::kMars || kDev == Device::Type::kMetax) {
      v += __shfl_down_sync(UINT64_MAX, v, offset, 32);
    } else {
      v += __shfl_down_sync(0xffffffffu, v, offset, 32);
    }
  }
  return v;
}

// Decode fast path for small token counts: one 32-lane sub-warp per
// (token-expert pair, intermediate column) computes both gate and up dot
// products using 128-bit vectorized BF16 loads when aligned.
template <Device::Type kDev, typename T>
__global__ void DecodeGateUpGeluKernel(
    const T* __restrict__ hidden, const T* __restrict__ w13,
    const int* __restrict__ ids, T* __restrict__ activated, int num_tokens,
    int topk, int hidden_size, int intermediate_size, int num_experts) {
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
    constexpr bool kIsBf16 =
        std::is_same_v<T, TypeMapType<kDev, DataType::kBFloat16>>;
    if constexpr (kIsBf16) {
      if (((hidden_size & 7) == 0) &&
          ((reinterpret_cast<uintptr_t>(hptr) & 15u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(w_gate) & 15u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(w_up) & 15u) == 0u)) {
        const uint4* h4 = reinterpret_cast<const uint4*>(hptr);
        const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate);
        const uint4* wu4 = reinterpret_cast<const uint4*>(w_up);
        const int k4 = hidden_size >> 3;
        int i = lane;
        for (; i + 32 < k4; i += 64) {
          const uint4 hv0 = h4[i];
          const uint4 hv1 = h4[i + 32];
          sum_gate += MoeDot8Bf16(hv0, wg4[i]) + MoeDot8Bf16(hv1, wg4[i + 32]);
          sum_up += MoeDot8Bf16(hv0, wu4[i]) + MoeDot8Bf16(hv1, wu4[i + 32]);
        }
        if (i < k4) {
          const uint4 hv = h4[i];
          sum_gate += MoeDot8Bf16(hv, wg4[i]);
          sum_up += MoeDot8Bf16(hv, wu4[i]);
        }
      } else {
        for (int i = lane; i < hidden_size; i += 32) {
          const float h = Caster<kDev>::template Cast<float>(hptr[i]);
          sum_gate =
              fmaf(h, Caster<kDev>::template Cast<float>(w_gate[i]), sum_gate);
          sum_up = fmaf(h, Caster<kDev>::template Cast<float>(w_up[i]), sum_up);
        }
      }
    } else {
      for (int i = lane; i < hidden_size; i += 32) {
        const float h = Caster<kDev>::template Cast<float>(hptr[i]);
        sum_gate =
            fmaf(h, Caster<kDev>::template Cast<float>(w_gate[i]), sum_gate);
        sum_up = fmaf(h, Caster<kDev>::template Cast<float>(w_up[i]), sum_up);
      }
    }
  }
  sum_gate = SubWarp32Sum<kDev>(sum_gate);
  sum_up = SubWarp32Sum<kDev>(sum_up);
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

// Weighted down-projection for the decode fast path: one 32-lane sub-warp
// computes one output element across all top-k experts using 128-bit
// vectorized BF16 loads when aligned.
template <Device::Type kDev, typename T>
__global__ void DecodeDownWeightedKernel(
    const T* __restrict__ activated, const T* __restrict__ w2,
    const float* __restrict__ weights, const int* __restrict__ ids,
    T* __restrict__ out, int num_tokens, int topk, int hidden_size,
    int intermediate_size, int num_experts) {
  const int lane = threadIdx.x & 31;
  const int idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (idx >= num_tokens * hidden_size) {
    return;
  }
  const int token = idx / hidden_size;
  const int h = idx - token * hidden_size;
  float total = 0.0f;
  constexpr bool kIsBf16 =
      std::is_same_v<T, TypeMapType<kDev, DataType::kBFloat16>>;
  const int k4 = intermediate_size >> 3;
  for (int k = 0; k < topk; ++k) {
    const int pair = token * topk + k;
    const int expert = ids[pair];
    float local = 0.0f;
    if (expert >= 0 && expert < num_experts) {
      const T* w_row = w2 + (static_cast<size_t>(expert) * hidden_size + h) *
                                intermediate_size;
      const T* a_row =
          activated + static_cast<size_t>(pair) * intermediate_size;
      if constexpr (kIsBf16) {
        if (((intermediate_size & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(a_row) & 15u) == 0u)) {
          const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
          const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
          for (int i = lane; i < k4; i += 32) {
            local += MoeDot8Bf16(w4[i], a4[i]);
          }
        } else {
          for (int i = lane; i < intermediate_size; i += 32) {
            local = fmaf(Caster<kDev>::template Cast<float>(w_row[i]),
                         Caster<kDev>::template Cast<float>(a_row[i]), local);
          }
        }
      } else {
        for (int i = lane; i < intermediate_size; i += 32) {
          local = fmaf(Caster<kDev>::template Cast<float>(w_row[i]),
                       Caster<kDev>::template Cast<float>(a_row[i]), local);
        }
      }
    }
    local = SubWarp32Sum<kDev>(local);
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

// Expert-parallel 2-row-per-block weighted down-projection for aligned BF16
// decode: 256 threads = 8 sub-warps of 32 lanes where each sub-warp evaluates
// a distinct routed expert (k = sw, sw + 8, ...) across 2 output rows (h0, h1)
// in explicit scalar registers, then reduces across the 8 sub-warps in shared
// memory. Preserves exact per-expert BF16 dot rounding while raising effective
// HBM bandwidth on Mars/MetaX Wave64 GPUs from ~956 GB/s to ~1,242 GB/s.
template <Device::Type kDev, typename T>
__global__ void DecodeDownExpertParallelR2Kernel(
    const T* __restrict__ activated, const T* __restrict__ w2,
    const float* __restrict__ weights, const int* __restrict__ ids,
    T* __restrict__ out, int num_tokens, int topk, int hidden_size,
    int intermediate_size, int num_experts) {
  const int token = static_cast<int>(blockIdx.y);
  const int h0 = static_cast<int>(blockIdx.x) * 2;
  const int h1 = h0 + 1;
  if (token >= num_tokens || h0 >= hidden_size) {
    return;
  }
  const int sw = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int k4 = intermediate_size >> 3;
  float v0 = 0.0f;
  float v1 = 0.0f;
  for (int k = sw; k < topk; k += 8) {
    const int pair = token * topk + k;
    const int expert = ids[pair];
    if (expert >= 0 && expert < num_experts) {
      const float wk = weights[pair];
      const uint4* w0 = reinterpret_cast<const uint4*>(
          w2 +
          (static_cast<size_t>(expert) * hidden_size + h0) * intermediate_size);
      const uint4* w1 =
          (h1 < hidden_size)
              ? reinterpret_cast<const uint4*>(
                    w2 + (static_cast<size_t>(expert) * hidden_size + h1) *
                             intermediate_size)
              : w0;
      const uint4* a4 = reinterpret_cast<const uint4*>(
          activated + static_cast<size_t>(pair) * intermediate_size);
      float l0 = 0.0f;
      float l1 = 0.0f;
      for (int i = lane; i < k4; i += 32) {
        const uint4 av = a4[i];
        l0 += MoeDot8Bf16(w0[i], av);
        l1 += MoeDot8Bf16(w1[i], av);
      }
      l0 = SubWarp32Sum<kDev>(l0);
      l1 = SubWarp32Sum<kDev>(l1);
      if (lane == 0) {
        const float d0 = Caster<kDev>::template Cast<float>(
            Caster<kDev>::template Cast<T>(l0));
        const float d1 = Caster<kDev>::template Cast<float>(
            Caster<kDev>::template Cast<T>(l1));
        v0 = fmaf(d0, wk, v0);
        v1 = fmaf(d1, wk, v1);
      }
    }
  }
  __shared__ float s0[8];
  __shared__ float s1[8];
  if (lane == 0) {
    s0[sw] = v0;
    s1[sw] = v1;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const float sum0 =
        (s0[0] + s0[1]) + (s0[2] + s0[3]) + (s0[4] + s0[5]) + (s0[6] + s0[7]);
    out[static_cast<size_t>(token) * hidden_size + h0] =
        Caster<kDev>::template Cast<T>(sum0);
    if (h1 < hidden_size) {
      const float sum1 =
          (s1[0] + s1[1]) + (s1[2] + s1[3]) + (s1[4] + s1[5]) + (s1[6] + s1[7]);
      out[static_cast<size_t>(token) * hidden_size + h1] =
          Caster<kDev>::template Cast<T>(sum1);
    }
  }
}

}  // namespace moe_fused_dense_gelu_detail
}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_MOE_FUSED_DENSE_GELU_KERNEL_CUH_
