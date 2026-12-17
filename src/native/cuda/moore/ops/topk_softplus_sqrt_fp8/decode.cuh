// Adapted from MooreThreads/vllm-musa bcf809f97acc40abb5d23b79b3bae0e1ea33259b,
// csrc/musa/moe/deepseek_v4_topk_softplus_sqrt_fp8.mu. Apache-2.0: LICENSE.
// Warp routing and selected-only hash scoring adapted from InfiniCore
// f16d6bb0fcc244cc4b393004551c318f62331d79, deepseek_v4_biased_topk/kernel
// and deepseek_v4_hash_topk/kernel_sglang. MIT: LICENSES/InfiniCore-MIT.txt.
#ifndef INFINI_OPS_MOORE_TOPK_SOFTPLUS_SQRT_FP8_DECODE_CUH_
#define INFINI_OPS_MOORE_TOPK_SOFTPLUS_SQRT_FP8_DECODE_CUH_

#include <musa_runtime.h>

#include <cstdint>

namespace infini::ops::moore_topk_softplus_sqrt_fp8_detail {
__device__ __forceinline__ float Score(float x) {
  return sqrtf(x > 20.0f ? x : log1pf(expf(x)));
}

// Each warp keeps its sorted Top-6. Rank all 48 finalists in parallel.
__device__ __forceinline__ void DecodeRow(const float* logits,
                                          const float* bias, float scale,
                                          float* weights, int32_t* indices) {
  const int expert = threadIdx.x;
  const int lane = expert & 31;
  const int warp = expert / 32;
  const size_t token = blockIdx.x;
  const float score = Score(logits[token * 256 + expert]);
  const float choice = score + (bias ? bias[expert] : 0.0f);
  // Keep ranks unique even for a non-finite input. The original score
  // remains untouched for normalization.
  float sorted = isnan(choice) ? -INFINITY : choice;
  int sorted_id = expert;
#pragma unroll
  for (int size = 2; size <= 32; size *= 2) {
#pragma unroll
    for (int delta = size / 2; delta; delta /= 2) {
      const float other = __shfl_xor_sync(0xffffffff, sorted, delta);
      const int other_id = __shfl_xor_sync(0xffffffff, sorted_id, delta);
      const bool better =
          other > sorted || (other == sorted && other_id < sorted_id);
      const bool take_better = ((lane & delta) == 0) == ((lane & size) == 0);
      if (better == take_better) {
        sorted = other;
        sorted_id = other_id;
      }
    }
  }
  __shared__ float choices[48], scores[256], selected[6];
  __shared__ int ids[48];
  scores[expert] = score;
  if (lane < 6) {
    choices[warp * 6 + lane] = sorted;
    ids[warp * 6 + lane] = sorted_id;
  }
  __syncthreads();

  // Four adjacent lanes count the candidates preceding one finalist.
  // Break ties by expert ID so each selected rank has exactly one writer.
  if (expert < 48 * 4) {
    const int candidate = expert / 4, part = lane % 4;
    const float value = choices[candidate];
    const int id = ids[candidate];
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 48; j += 4) {
      const float other = choices[j + part];
      rank += other > value || (other == value && ids[j + part] < id);
    }
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (rank < 6 && part == 0) {
      selected[rank] = scores[id];
      indices[token * 6 + rank] = id;
    }
  }
  __syncthreads();
  if (expert < 6) {
    // Preserve the sequential FP32 sum in descending choice order.
    float total = 0;
#pragma unroll
    for (int j = 0; j < 6; ++j) total += selected[j];
    weights[token * 6 + expert] = (selected[expert] / total) * scale;
  }
}

}  // namespace infini::ops::moore_topk_softplus_sqrt_fp8_detail
#endif
