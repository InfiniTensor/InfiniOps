#pragma once

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/ops/topk_softmax/kernel.cuh"

namespace infini::ops::hygon_moe {

// A subgroup owns one token. Retain the original reduction tree (stride
// 64, 32, 16, ...) so that near ties see the same rounded probabilities.
static __global__ void TopkSmall(const __nv_bfloat16* logits, float* weights,
                                 int* ids, int* pairs, int tokens, int experts,
                                 int k, bool renormalize) {
  constexpr int width = 32;
  const int lane = threadIdx.x % width;
  const int t = (blockIdx.x * blockDim.x + threadIdx.x) / width;
  if (t >= tokens) return;

  float scores[4];
  float peak = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = lane + i * width;
    scores[i] = e < experts ? Caster<Device::Type::kHygon>::Cast<float>(
                                  logits[size_t(t) * experts + e])
                            : -INFINITY;
    peak = fmaxf(peak, scores[i]);
  }
  for (int d = width / 2; d; d /= 2)
    peak = fmaxf(peak, __shfl_xor(peak, d, width));
#pragma unroll
  for (auto& score : scores) score = expf(score - peak);
  float sum = (scores[0] + scores[2]) + (scores[1] + scores[3]);
  for (int d = width / 2; d; d /= 2) sum += __shfl_xor(sum, d, width);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float p = scores[i] / sum;
    scores[i] = lane + i * width < experts ? (isfinite(p) ? p : 0.f) : -1.f;
  }

  float selected = 0.f, weight = 0.f;
  int expert = -1;
  for (int r = 0; r < k; ++r) {
    float best = scores[0];
    int id = lane;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      if (scores[i] > best) {
        best = scores[i];
        id = lane + i * width;
      }
    }
    for (int d = width / 2; d; d /= 2) {
      const float other = __shfl_xor(best, d, width);
      const int index = __shfl_xor(id, d, width);
      if (topk_softmax_detail::IsBetter(other, index, best, id)) {
        best = other;
        id = index;
      }
    }
    selected += best;
    if (lane == r) {
      weight = best;
      expert = id;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (lane + i * width == id) scores[i] = -1.f;
  }
  if (lane < k) {
    const size_t pos = size_t(t) * k + lane;
    weights[pos] =
        weight * (renormalize && selected > 0 ? 1.f / selected : 1.f);
    ids[pos] = expert;
    pairs[pos] = lane * tokens + t;
  }
}
}  // namespace infini::ops::hygon_moe
