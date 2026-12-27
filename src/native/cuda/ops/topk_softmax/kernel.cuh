#ifndef INFINI_OPS_CUDA_TOPK_SOFTMAX_KERNEL_CUH_
#define INFINI_OPS_CUDA_TOPK_SOFTMAX_KERNEL_CUH_

/*
 * Portions of this kernel are adapted from vLLM's `topk_softmax` CUDA
 * implementation:
 * https://github.com/vllm-project/vllm/blob/2f75e7f712fb2a013ce05ff357d94135231c8ae2/csrc/libtorch_stable/moe/topk_softmax_kernels.cu
 * Copyright 2024 The vLLM team.
 * Copyright 1993-2023 NVIDIA Corporation and affiliates.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "native/cuda/caster.cuh"

namespace infini::ops {
namespace topk_softmax_detail {

template <unsigned int kBlockSize>
__device__ __forceinline__ float BlockMax(float value) {
  __shared__ float values[kBlockSize];
  values[threadIdx.x] = value;
  __syncthreads();

  for (unsigned int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      values[threadIdx.x] =
          fmaxf(values[threadIdx.x], values[threadIdx.x + stride]);
    }
    __syncthreads();
  }

  return values[0];
}

template <unsigned int kBlockSize>
__device__ __forceinline__ float BlockSum(float value) {
  __shared__ float values[kBlockSize];
  values[threadIdx.x] = value;
  __syncthreads();

  for (unsigned int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      values[threadIdx.x] += values[threadIdx.x + stride];
    }
    __syncthreads();
  }

  return values[0];
}

__device__ __forceinline__ bool IsBetter(float value, int32_t index,
                                         float best_value, int32_t best_index) {
  if (index < 0) {
    return false;
  }
  if (best_index < 0) {
    return true;
  }
  return value > best_value || (value == best_value && index < best_index);
}

template <unsigned int kBlockSize>
__device__ __forceinline__ void BlockBest(float& value, int32_t& index) {
  __shared__ float values[kBlockSize];
  __shared__ int32_t indices[kBlockSize];
  values[threadIdx.x] = value;
  indices[threadIdx.x] = index;
  __syncthreads();

  for (unsigned int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride &&
        IsBetter(values[threadIdx.x + stride], indices[threadIdx.x + stride],
                 values[threadIdx.x], indices[threadIdx.x])) {
      values[threadIdx.x] = values[threadIdx.x + stride];
      indices[threadIdx.x] = indices[threadIdx.x + stride];
    }
    __syncthreads();
  }

  value = values[0];
  index = indices[0];
}

template <Device::Type kDevice, typename Input>
__device__ __forceinline__ float ToFloat(Input value) {
  return Caster<kDevice>::template Cast<float>(value);
}

template <Device::Type kDevice, typename Input>
__device__ __forceinline__ float Score(Input value, float softcap) {
  const float x = ToFloat<kDevice>(value);
  return softcap == 0.0f ? x : tanhf(x / softcap) * softcap;
}

template <unsigned int kBlockSize, Device::Type kDevice, typename Input,
          typename Index>
__global__ void TopkSoftmaxKernel(const Input* __restrict__ gating_output,
                                  const float* __restrict__ bias,
                                  const uint8_t* __restrict__ is_padding,
                                  float* __restrict__ topk_weights,
                                  Index* __restrict__ topk_indices,
                                  int32_t* __restrict__ token_expert_indices,
                                  int32_t num_tokens, int32_t num_experts,
                                  int32_t topk, bool renormalize, float softcap,
                                  float min_sum = 0.0f) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int64_t input_offset = static_cast<int64_t>(token) * num_experts;
  const int64_t output_offset = static_cast<int64_t>(token) * topk;

  float thread_max = -FLT_MAX;
  for (int32_t expert = static_cast<int32_t>(threadIdx.x); expert < num_experts;
       expert += kBlockSize) {
    thread_max =
        fmaxf(thread_max,
              Score<kDevice>(gating_output[input_offset + expert], softcap));
  }
  const float row_max = BlockMax<kBlockSize>(thread_max);

  float thread_sum = 0.0f;
  for (int32_t expert = static_cast<int32_t>(threadIdx.x); expert < num_experts;
       expert += kBlockSize) {
    const float value =
        Score<kDevice>(gating_output[input_offset + expert], softcap);
    thread_sum += expf(value - row_max);
  }
  const float row_sum = BlockSum<kBlockSize>(thread_sum);

  float selected_sum = 0.0f;
  for (int32_t rank = 0; rank < topk; ++rank) {
    float thread_best = -FLT_MAX;
    int32_t thread_index = -1;

    for (int32_t expert = static_cast<int32_t>(threadIdx.x);
         expert < num_experts; expert += kBlockSize) {
      bool selected = false;
      for (int32_t prior_rank = 0; prior_rank < rank; ++prior_rank) {
        if (static_cast<int64_t>(topk_indices[output_offset + prior_rank]) ==
            expert) {
          selected = true;
          break;
        }
      }
      if (selected) {
        continue;
      }

      const float value =
          Score<kDevice>(gating_output[input_offset + expert], softcap);
      float score = expf(value - row_max) / row_sum;
      if (!isfinite(score)) {
        score = 0.0f;
      }
      const float selection_score = score + (bias ? bias[expert] : 0.0f);
      if (IsBetter(selection_score, expert, thread_best, thread_index)) {
        thread_best = selection_score;
        thread_index = expert;
      }
    }

    BlockBest<kBlockSize>(thread_best, thread_index);
    if (threadIdx.x == 0) {
      const float value =
          Score<kDevice>(gating_output[input_offset + thread_index], softcap);
      float weight = expf(value - row_max) / row_sum;
      if (!isfinite(weight)) {
        weight = 0.0f;
      }
      topk_weights[output_offset + rank] = weight;
      topk_indices[output_offset + rank] = static_cast<Index>(thread_index);
      token_expert_indices[output_offset + rank] = rank * num_tokens + token;
      selected_sum += weight;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const float scale =
        renormalize && selected_sum > 0.0f ? 1.0f / selected_sum : 1.0f;
    const bool padding = is_padding && is_padding[token] != 0;
    for (int32_t rank = 0; rank < topk; ++rank) {
      if (renormalize && min_sum > 0.0f) {
        topk_weights[output_offset + rank] /= fmaxf(selected_sum, min_sum);
      } else {
        topk_weights[output_offset + rank] *= scale;
      }
      if (padding) {
        topk_indices[output_offset + rank] = static_cast<Index>(-1);
      }
    }
  }
}

// 32-lane variant of TopkSoftmaxKernel<256> for num_experts <= 256, topk <= 16
// and no bias. Lanes sum groups of eight experts before the warp reduction.
// Rounding can differ from the block reduction. Ties favor the lower ID.
template <Device::Type kDevice, typename Input, typename Index,
          bool kEnablePacked = true>
__global__ void TopkSoftmaxWarpKernel(
    const Input* __restrict__ gating_output, const float* __restrict__ bias,
    const uint8_t* __restrict__ is_padding, float* __restrict__ topk_weights,
    Index* __restrict__ topk_indices,
    int32_t* __restrict__ token_expert_indices, int32_t num_tokens,
    int32_t num_experts, int32_t topk, bool renormalize, float softcap,
    float min_sum = 0.0f, const void* __restrict__ shared_logits = nullptr,
    int64_t shared_stride = 0, int32_t shared_expert = -1,
    int32_t out_stride = 0) {
  constexpr int kSlots = 8;
  const unsigned full = 0xffffffffu;
  const int lane = static_cast<int>(threadIdx.x);
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int64_t input_offset = static_cast<int64_t>(token) * num_experts;
  const int64_t output_offset =
      static_cast<int64_t>(token) * (out_stride ? out_stride : topk);

  float vmax[kSlots];
  float vals[kSlots];
  int32_t index[kSlots];
  float row_max = -FLT_MAX;
#pragma unroll
  for (int j = 0; j < kSlots; ++j) {
    const int32_t idx = kSlots * lane + j;
    if (idx < num_experts) {
      index[j] = idx;
      const float v =
          Score<kDevice>(gating_output[input_offset + idx], softcap);
      vals[j] = v;
      row_max = fmaxf(row_max, v);
    } else {
      index[j] = -1;
      vals[j] = -FLT_MAX;
    }
  }
#pragma unroll
  for (int distance = 16; distance > 0; distance >>= 1) {
    row_max = fmaxf(row_max, __shfl_xor_sync(full, row_max, distance));
  }

  float row_sum = 1.0f;
  const bool skip_full_softmax = renormalize && !(min_sum > 0.0f);
  if (!skip_full_softmax) {
    float local_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kSlots; ++j) {
      if (index[j] >= 0) {
        local_sum += expf(vals[j] - row_max);
      }
    }
#pragma unroll
    for (int distance = 16; distance > 0; distance >>= 1) {
      local_sum += __shfl_xor_sync(full, local_sum, distance);
    }
    row_sum = local_sum;
  }

#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || \
    (defined(__IXCC__) && __IVCORE_ARCH_LIST__ == 11)
  // Pack exact BF16 scores and inverse expert IDs for a single warp max.
  // Zero keys are reserved for previously selected entries.
  unsigned keys[kSlots];
#if defined(__IXCC__) && __IVCORE_ARCH_LIST__ == 11
  constexpr int kPackedExperts = 128;
#else
  constexpr int kPackedExperts = 256;
#endif
  bool packed = false;
  if (kEnablePacked && num_experts == kPackedExperts && topk == 8 &&
      softcap == 0.0f) {
    bool packable = true;
#pragma unroll
    for (int j = 0; j < kSlots; ++j) {
      const int id = kSlots * lane + j;
      if (id >= kPackedExperts) {
        keys[j] = 0;
        continue;
      }
      const float v = vals[j];
      const unsigned bits = v == 0.0f ? 0u : __float_as_uint(v);
      packable &= isfinite(v) && (bits & 0xffffu) == 0;
      const unsigned ordered =
          (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
      keys[j] = (ordered & 0xffff0000u) | (255u - id);
    }
    packed = __all_sync(full, packable);
  }
#endif
  float selected_weights[16];
  float selected_sum = 0.0f;
  const bool padding = is_padding && is_padding[token] != 0;
  for (int rank = 0; rank < topk; ++rank) {
    float best = -FLT_MAX;
    int32_t best_index = -1;
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800) || \
    (defined(__IXCC__) && __IVCORE_ARCH_LIST__ == 11)
    if (packed) {
      unsigned local = 0;
#pragma unroll
      for (int j = 0; j < kSlots; ++j) local = max(local, keys[j]);
#if defined(__IXCC__) && __IVCORE_ARCH_LIST__ == 11
#pragma unroll
      for (int d = 16; d; d >>= 1)
        local = max(local, __shfl_xor_sync(full, local, d, 32));
      const unsigned winner = local;
#else
      const unsigned winner = __reduce_max_sync(full, local);
#endif
      best_index = 255 - static_cast<int>(winner & 255u);
      const unsigned raw =
          (winner & 0x80000000u) ? (winner ^ 0x80000000u) : ~winner;
      best = __uint_as_float(raw & 0xffff0000u);
#pragma unroll
      for (int j = 0; j < kSlots; ++j) {
        if (keys[j] == winner) keys[j] = 0;
      }
    } else
#endif
    {
#pragma unroll
      for (int j = 0; j < kSlots; ++j) {
        if (IsBetter(vals[j], index[j], best, best_index)) {
          best = vals[j];
          best_index = index[j];
        }
      }
#pragma unroll
      for (int distance = 16; distance > 0; distance >>= 1) {
        const float other_value = __shfl_xor_sync(full, best, distance);
        const int32_t other_index = __shfl_xor_sync(full, best_index, distance);
        if (IsBetter(other_value, other_index, best, best_index)) {
          best = other_value;
          best_index = other_index;
        }
      }
    }
    if (lane == 0) {
      float weight = 0.0f;
      if (best_index >= 0) {
        weight = skip_full_softmax ? expf(best - row_max)
                                   : (expf(best - row_max) / row_sum);
        if (!isfinite(weight)) weight = 0.0f;
      }
      selected_weights[rank] = weight;
      topk_indices[output_offset + rank] =
          padding ? static_cast<Index>(-1) : static_cast<Index>(best_index);
      token_expert_indices[output_offset + rank] = rank * num_tokens + token;
      selected_sum += weight;
    }
#pragma unroll
    for (int j = 0; j < kSlots; ++j) {
      if (index[j] == best_index) vals[j] = -FLT_MAX;
    }
  }

  if (lane == 0) {
    const float inv =
        renormalize ? (min_sum > 0.0f
                           ? (1.0f / fmaxf(selected_sum, min_sum))
                           : (selected_sum > 0.0f ? 1.0f / selected_sum : 1.0f))
                    : 1.0f;
    for (int rank = 0; rank < topk; ++rank) {
      topk_weights[output_offset + rank] = selected_weights[rank] * inv;
    }
    if (shared_logits) {
      // Same sigmoid and rounding as MoeAppendSharedRoute on the bf16 logit.
      const float raw = static_cast<float>(static_cast<const Input*>(
          shared_logits)[static_cast<int64_t>(token) * shared_stride]);
      topk_weights[output_offset + topk] =
          padding ? 0.0f : 1.0f / (1.0f + expf(-raw));
      topk_indices[output_offset + topk] =
          padding ? static_cast<Index>(-1) : static_cast<Index>(shared_expert);
      token_expert_indices[output_offset + topk] = topk * num_tokens + token;
    }
  }
}

}  // namespace topk_softmax_detail
}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_TOPK_SOFTMAX_KERNEL_CUH_
