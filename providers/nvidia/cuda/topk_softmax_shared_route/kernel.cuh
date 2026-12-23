// Adapted from InfiniOps 4d32ac4, src/native/cuda/ops/topk_softmax/kernel.cuh.
#pragma once
#include <cfloat>

namespace infini::ops::nvidia::topk_softmax_shared_route {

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

template <typename Input>
__device__ __forceinline__ float Score(Input value, float softcap) {
  const float x = static_cast<float>(value);
  return softcap == 0.0f ? x : tanhf(x / softcap) * softcap;
}

template <typename Input, typename Index>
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

  float vals[kSlots];
  int32_t index[kSlots];
  float row_max = -FLT_MAX;
#pragma unroll
  for (int j = 0; j < kSlots; ++j) {
    const int32_t idx = kSlots * lane + j;
    if (idx < num_experts) {
      index[j] = idx;
      const float v =
          Score(gating_output[input_offset + idx], softcap);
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Pack exact BF16 scores and inverse expert IDs for a single warp max.
  // Zero keys are reserved for previously selected entries.
  unsigned keys[kSlots];
  // Pack when all live scores are exactly representable. A zero key is
  // strictly below every finite live score and marks absent/consumed lanes.
  bool packable = true;
#pragma unroll
  for (int j = 0; j < kSlots; ++j) {
    if (index[j] < 0) { keys[j] = 0; continue; }
    const float v = vals[j];
    const unsigned bits = v == 0.0f ? 0u : __float_as_uint(v);
    packable &= isfinite(v) && (bits & 0xffffu) == 0;
    const unsigned ordered =
        (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    keys[j] = (ordered & 0xffff0000u) | (255u - (kSlots * lane + j));
  }
  const bool packed = __all_sync(full, packable);
#endif
  float selected_weights[16];
  float selected_sum = 0.0f;
  const bool padding = is_padding && is_padding[token] != 0;
  for (int rank = 0; rank < topk; ++rank) {
    float best = -FLT_MAX;
    int32_t best_index = -1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (packed) {
      unsigned local = 0;
#pragma unroll
      for (int j = 0; j < kSlots; ++j) local = max(local, keys[j]);
      const unsigned winner = __reduce_max_sync(full, local);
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
      if (index[j] == best_index) index[j] = -1;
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

} // namespace infini::ops::nvidia::topk_softmax_shared_route
