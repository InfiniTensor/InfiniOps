#ifndef INFINI_OPS_ILUVATAR_GROUPED_TOPK_KERNEL_CUH_
#define INFINI_OPS_ILUVATAR_GROUPED_TOPK_KERNEL_CUH_

/*
 * Semantics and routing behavior are adapted from vLLM's `grouped_topk` CUDA
 * implementation:
 * https://github.com/vllm-project/vllm/blob/ffc4f08c8ee130d4ea6347c1bf31ffd4f8af28ab/csrc/libtorch_stable/moe/grouped_topk_kernels.cu
 * which is adapted from NVIDIA TensorRT-LLM's `noAuxTcKernels.cu`.
 * Copyright (c) 2025, The vLLM team.
 * Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cmath>
#include <cstdint>
#include <limits>

#include "native/cuda/iluvatar/caster.cuh"

namespace infini::ops::grouped_topk_detail {

constexpr unsigned int kBlockSize = 256;
constexpr unsigned int kWarpSize = 32;
constexpr unsigned int kFullWarpMask = 0xffffffff;
constexpr int32_t kMaxNumGroups = 32;

template <typename T>
__device__ __forceinline__ float ToFloat(T value) {
  return Caster<Device::Type::kIluvatar>::template Cast<float>(value);
}

template <typename T>
__device__ __forceinline__ T FromFloat(float value) {
  return Caster<Device::Type::kIluvatar>::template Cast<T>(value);
}

template <typename Score, int kScoringFunc>
__device__ __forceinline__ Score ApplyScoring(Score value) {
  if constexpr (kScoringFunc == 0) {
    return value;
  } else if constexpr (kScoringFunc == 1) {
    const float input = ToFloat(value);
    return FromFloat<Score>(0.5f * tanhf(0.5f * input) + 0.5f);
  } else {
    const float input = ToFloat(value);
    const float magnitude = fabsf(input);
    const float softplus = log1pf(expf(-magnitude)) + magnitude;
    return FromFloat<Score>(sqrtf(softplus));
  }
}

template <typename Score, typename Bias, int kScoringFunc>
__device__ __forceinline__ float SelectionScore(Score score, Bias bias) {
  const auto routed_score = ApplyScoring<Score, kScoringFunc>(score);
  const auto routed_bias = FromFloat<Score>(ToFloat(bias));
  return ToFloat(
      FromFloat<Score>(ToFloat(routed_score) + ToFloat(routed_bias)));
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

__device__ __forceinline__ void InsertTopTwo(float value, float& largest,
                                             float& second_largest) {
  if (value > largest) {
    second_largest = largest;
    largest = value;
  } else if (value > second_largest) {
    second_largest = value;
  }
}

template <unsigned int kSize>
__device__ __forceinline__ void BlockBest(float& value, int32_t& index) {
  __shared__ float values[kSize];
  __shared__ int32_t indices[kSize];
  values[threadIdx.x] = value;
  indices[threadIdx.x] = index;
  __syncthreads();

  for (unsigned int stride = kSize / 2; stride > 0; stride >>= 1) {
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

template <typename Score, typename Bias, int kScoringFunc>
__device__ __forceinline__ float GroupScore(const Score* scores,
                                            const Bias* bias, int32_t group,
                                            int32_t num_experts_per_group,
                                            int32_t lane) {
  const int32_t first_expert = group * num_experts_per_group;
  float largest = -std::numeric_limits<float>::infinity();
  float second_largest = -std::numeric_limits<float>::infinity();

  for (int32_t local_expert = lane; local_expert < num_experts_per_group;
       local_expert += kWarpSize) {
    const int32_t expert = first_expert + local_expert;
    InsertTopTwo(
        SelectionScore<Score, Bias, kScoringFunc>(scores[expert], bias[expert]),
        largest, second_largest);
  }

  for (int32_t offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    const float other_largest =
        __shfl_down_sync(kFullWarpMask, largest, offset);
    const float other_second =
        __shfl_down_sync(kFullWarpMask, second_largest, offset);
    if (lane + offset < static_cast<int32_t>(kWarpSize)) {
      InsertTopTwo(other_largest, largest, second_largest);
      InsertTopTwo(other_second, largest, second_largest);
    }
  }

  return ToFloat(FromFloat<Score>(largest + second_largest));
}

template <typename Score, typename Bias, int kScoringFunc>
__global__ void GroupedTopkKernel(
    const Score* __restrict__ scores, const Bias* __restrict__ bias,
    float* __restrict__ topk_values, int32_t* __restrict__ topk_indices,
    int32_t num_experts, int32_t num_expert_group, int32_t topk_group,
    int32_t topk, bool renormalize, double routed_scaling_factor) {
  __shared__ float group_scores[kMaxNumGroups];
  __shared__ int32_t selected_groups[kMaxNumGroups];
  __shared__ int32_t proceed;

  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int32_t thread = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = thread / static_cast<int32_t>(kWarpSize);
  const int32_t lane = thread % static_cast<int32_t>(kWarpSize);
  const int32_t num_warps = static_cast<int32_t>(kBlockSize / kWarpSize);
  const int32_t num_experts_per_group = num_experts / num_expert_group;
  const int64_t scores_offset = static_cast<int64_t>(token) * num_experts;
  const int64_t output_offset = static_cast<int64_t>(token) * topk;
  const auto token_scores = scores + scores_offset;

  if (thread < kMaxNumGroups) {
    group_scores[thread] = -std::numeric_limits<float>::infinity();
    selected_groups[thread] = 0;
  }
  __syncthreads();

  for (int32_t group = warp; group < num_expert_group; group += num_warps) {
    const float score = GroupScore<Score, Bias, kScoringFunc>(
        token_scores, bias, group, num_experts_per_group, lane);
    if (lane == 0) {
      group_scores[group] = score;
    }
  }
  __syncthreads();

  if (thread == 0) {
    proceed = 1;
    for (int32_t rank = 0; rank < topk_group; ++rank) {
      float best_value = -std::numeric_limits<float>::infinity();
      int32_t best_group = -1;
      for (int32_t group = 0; group < num_expert_group; ++group) {
        if (!selected_groups[group] &&
            IsBetter(group_scores[group], group, best_value, best_group)) {
          best_value = group_scores[group];
          best_group = group;
        }
      }
      if (best_group < 0 ||
          best_value == -std::numeric_limits<float>::infinity()) {
        proceed = 0;
        break;
      }
      selected_groups[best_group] = 1;
    }
  }
  __syncthreads();

  if (!proceed) {
    if (thread < topk) {
      topk_indices[output_offset + thread] = thread;
      topk_values[output_offset + thread] = 1.0f / static_cast<float>(topk);
    }
    return;
  }

  for (int32_t rank = 0; rank < topk; ++rank) {
    float best_value = -std::numeric_limits<float>::infinity();
    int32_t best_expert = -1;

    for (int32_t expert = thread; expert < num_experts;
         expert += static_cast<int32_t>(kBlockSize)) {
      if (!selected_groups[expert / num_experts_per_group]) {
        continue;
      }

      bool already_selected = false;
      for (int32_t prior_rank = 0; prior_rank < rank; ++prior_rank) {
        if (topk_indices[output_offset + prior_rank] == expert) {
          already_selected = true;
          break;
        }
      }
      if (already_selected || !isfinite(ToFloat(token_scores[expert]))) {
        continue;
      }

      const float selection_score = SelectionScore<Score, Bias, kScoringFunc>(
          token_scores[expert], bias[expert]);
      if (IsBetter(selection_score, expert, best_value, best_expert)) {
        best_value = selection_score;
        best_expert = expert;
      }
    }

    BlockBest<kBlockSize>(best_value, best_expert);
    if (thread == 0) {
      if (best_expert < 0) {
        best_expert = 0;
      }
      topk_indices[output_offset + rank] = best_expert;
      topk_values[output_offset + rank] =
          ToFloat(ApplyScoring<Score, kScoringFunc>(token_scores[best_expert]));
    }
    __syncthreads();
  }

  if (thread == 0) {
    float scale = static_cast<float>(routed_scaling_factor);
    if (renormalize) {
      float topk_sum = 1e-20f;
      for (int32_t rank = 0; rank < topk; ++rank) {
        topk_sum += topk_values[output_offset + rank];
      }
      scale /= topk_sum;
    }
    for (int32_t rank = 0; rank < topk; ++rank) {
      topk_values[output_offset + rank] *= scale;
    }
  }
}

// Same total order as the block-wide kernel: higher score first, smaller expert
// index on ties.
__device__ __forceinline__ bool UngroupedBetter(float value, int32_t index,
                                                float best_value,
                                                int32_t best_index) {
  if (index < 0) {
    return false;
  }
  if (best_index < 0) {
    return true;
  }
  return value > best_value || (value == best_value && index < best_index);
}

constexpr int kUngroupedMaxTopk = 16;
constexpr int kUngroupedBlockThreads = 256;
constexpr int kUngroupedNumWarps = kUngroupedBlockThreads / kWarpSize;

// Fast path for `num_expert_group == 1` (no group filtering): one 256-thread
// block per token so small decode batches (e.g. b=4) run across multiple SMs in
// parallel. When num_experts <= 256 each thread holds its single expert in
// registers with zero local-array spilling and uses warp-shuffle + 8-warp
// shared reduction per top-k slot.
template <typename Score, typename Bias, int kScoringFunc>
__global__ void GroupedTopkUngroupedKernel(
    const Score* __restrict__ scores, const Bias* __restrict__ bias,
    float* __restrict__ topk_values, int32_t* __restrict__ topk_indices,
    int32_t num_tokens, int32_t num_experts, int32_t topk, bool renormalize,
    double routed_scaling_factor) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  if (token >= num_tokens) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid / static_cast<int32_t>(kWarpSize);
  const int32_t lane = tid % static_cast<int32_t>(kWarpSize);
  const Score* token_scores =
      scores + static_cast<int64_t>(token) * num_experts;
  const int64_t output_offset = static_cast<int64_t>(token) * topk;

  __shared__ float s_warp_val[kUngroupedNumWarps];
  __shared__ int32_t s_warp_idx[kUngroupedNumWarps];
  __shared__ int32_t s_winner_idx;
  __shared__ float s_selected_routed[kUngroupedMaxTopk];

  if (num_experts <= kUngroupedBlockThreads) {
    float my_sel = -std::numeric_limits<float>::infinity();
    int32_t my_idx = -1;
    float my_routed = 0.0f;
    if (tid < num_experts) {
      const Score raw = token_scores[tid];
      my_routed = ToFloat(ApplyScoring<Score, kScoringFunc>(raw));
      if (isfinite(ToFloat(raw))) {
        my_sel = SelectionScore<Score, Bias, kScoringFunc>(raw, bias[tid]);
        my_idx = tid;
      }
    }
    __shared__ float s_routed[kUngroupedBlockThreads];
    if (tid < num_experts) {
      s_routed[tid] = my_routed;
    }

    for (int32_t rank = 0; rank < topk; ++rank) {
      float best_val = my_sel;
      int32_t best_idx = my_idx;
#pragma unroll
      for (int32_t offset = static_cast<int32_t>(kWarpSize) / 2; offset > 0;
           offset >>= 1) {
        const float ov = __shfl_xor_sync(kFullWarpMask, best_val, offset);
        const int32_t oi = __shfl_xor_sync(kFullWarpMask, best_idx, offset);
        if (UngroupedBetter(ov, oi, best_val, best_idx)) {
          best_val = ov;
          best_idx = oi;
        }
      }
      if (lane == 0) {
        s_warp_val[warp] = best_val;
        s_warp_idx[warp] = best_idx;
      }
      __syncthreads();

      if (warp == 0) {
        float wv = (lane < kUngroupedNumWarps)
                       ? s_warp_val[lane]
                       : -std::numeric_limits<float>::infinity();
        int32_t wi = (lane < kUngroupedNumWarps) ? s_warp_idx[lane] : -1;
#pragma unroll
        for (int32_t offset = kUngroupedNumWarps / 2; offset > 0;
             offset >>= 1) {
          const float ov = __shfl_xor_sync(kFullWarpMask, wv, offset);
          const int32_t oi = __shfl_xor_sync(kFullWarpMask, wi, offset);
          if (UngroupedBetter(ov, oi, wv, wi)) {
            wv = ov;
            wi = oi;
          }
        }
        if (lane == 0) {
          s_winner_idx = wi;
          if (wi < 0) {
            topk_indices[output_offset + rank] = 0;
            s_selected_routed[rank] = s_routed[0];
          } else {
            topk_indices[output_offset + rank] = wi;
            s_selected_routed[rank] = s_routed[wi];
          }
        }
      }
      __syncthreads();
      if (my_idx == s_winner_idx) {
        my_sel = -std::numeric_limits<float>::infinity();
        my_idx = -1;
      }
    }

    if (tid == 0) {
      float scale = static_cast<float>(routed_scaling_factor);
      if (renormalize) {
        float topk_sum = 1e-20f;
        for (int32_t rank = 0; rank < topk; ++rank) {
          topk_sum += s_selected_routed[rank];
        }
        scale /= topk_sum;
      }
      for (int32_t rank = 0; rank < topk; ++rank) {
        topk_values[output_offset + rank] = s_selected_routed[rank] * scale;
      }
    }
    return;
  }

  // General ungrouped fallback for num_experts > 256.
  extern __shared__ float ext_shared[];
  float* s_routed_ext = ext_shared;
  float* s_sel_ext = ext_shared + num_experts;
  for (int32_t e = tid; e < num_experts; e += kUngroupedBlockThreads) {
    const Score raw = token_scores[e];
    s_routed_ext[e] = ToFloat(ApplyScoring<Score, kScoringFunc>(raw));
    s_sel_ext[e] = isfinite(ToFloat(raw))
                       ? SelectionScore<Score, Bias, kScoringFunc>(raw, bias[e])
                       : -std::numeric_limits<float>::infinity();
  }
  __syncthreads();

  for (int32_t rank = 0; rank < topk; ++rank) {
    float best_val = -std::numeric_limits<float>::infinity();
    int32_t best_idx = -1;
    for (int32_t e = tid; e < num_experts; e += kUngroupedBlockThreads) {
      const float v = s_sel_ext[e];
      if (isfinite(v) && UngroupedBetter(v, e, best_val, best_idx)) {
        best_val = v;
        best_idx = e;
      }
    }
#pragma unroll
    for (int32_t offset = static_cast<int32_t>(kWarpSize) / 2; offset > 0;
         offset >>= 1) {
      const float ov = __shfl_xor_sync(kFullWarpMask, best_val, offset);
      const int32_t oi = __shfl_xor_sync(kFullWarpMask, best_idx, offset);
      if (UngroupedBetter(ov, oi, best_val, best_idx)) {
        best_val = ov;
        best_idx = oi;
      }
    }
    if (lane == 0) {
      s_warp_val[warp] = best_val;
      s_warp_idx[warp] = best_idx;
    }
    __syncthreads();
    if (warp == 0) {
      float wv = (lane < kUngroupedNumWarps)
                     ? s_warp_val[lane]
                     : -std::numeric_limits<float>::infinity();
      int32_t wi = (lane < kUngroupedNumWarps) ? s_warp_idx[lane] : -1;
#pragma unroll
      for (int32_t offset = kUngroupedNumWarps / 2; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(kFullWarpMask, wv, offset);
        const int32_t oi = __shfl_xor_sync(kFullWarpMask, wi, offset);
        if (UngroupedBetter(ov, oi, wv, wi)) {
          wv = ov;
          wi = oi;
        }
      }
      if (lane == 0) {
        if (wi < 0) {
          topk_indices[output_offset + rank] = 0;
          s_selected_routed[rank] = s_routed_ext[0];
        } else {
          topk_indices[output_offset + rank] = wi;
          s_selected_routed[rank] = s_routed_ext[wi];
          s_sel_ext[wi] = -std::numeric_limits<float>::infinity();
        }
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    float scale = static_cast<float>(routed_scaling_factor);
    if (renormalize) {
      float topk_sum = 1e-20f;
      for (int32_t rank = 0; rank < topk; ++rank) {
        topk_sum += s_selected_routed[rank];
      }
      scale /= topk_sum;
    }
    for (int32_t rank = 0; rank < topk; ++rank) {
      topk_values[output_offset + rank] = s_selected_routed[rank] * scale;
    }
  }
}

}  // namespace infini::ops::grouped_topk_detail

#endif  // INFINI_OPS_ILUVATAR_GROUPED_TOPK_KERNEL_CUH_
