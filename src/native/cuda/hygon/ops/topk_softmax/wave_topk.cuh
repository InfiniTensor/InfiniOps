#ifndef INFINI_OPS_HYGON_WAVE_TOPK_CUH_
#define INFINI_OPS_HYGON_WAVE_TOPK_CUH_

#include "native/cuda/ops/topk_softmax/kernel.cuh"

namespace infini::ops::topk_softmax_detail {

template <typename Input, typename Index>
__global__ void HygonWaveTopkSoftmax(const Input* logits, float* weights,
                                     Index* indices,
                                     int32_t* token_expert_indices,
                                     int32_t num_tokens, int32_t topk,
                                     bool renormalize) {
  constexpr int kWave = 64;
  constexpr auto kMask = 0xffffffffffffffffull;
  const int lane = threadIdx.x;
  const int token = blockIdx.x;
  const auto* row = logits + static_cast<int64_t>(token) * 128;
  auto* out_weights = weights + static_cast<int64_t>(token) * topk;
  auto* out_indices = indices + static_cast<int64_t>(token) * topk;
  auto* out_sources = token_expert_indices + static_cast<int64_t>(token) * topk;

  const float low = ToFloat<Device::Type::kHygon>(row[lane]);
  const float high = ToFloat<Device::Type::kHygon>(row[lane + kWave]);
  float largest = fmaxf(-FLT_MAX, fmaxf(low, high));
  for (int d = 32; d > 0; d /= 2) {
    largest = fmaxf(largest, __shfl_xor_sync(kMask, largest, d, kWave));
  }
  const float a = expf(low - largest);
  const float b = expf(high - largest);
  float sum = a + b;
  for (int d = 32; d > 0; d /= 2) {
    sum += __shfl_xor_sync(kMask, sum, d, kWave);
  }

  float weight0 = a / sum, weight1 = b / sum;
  if (!isfinite(weight0)) weight0 = 0.0f;
  if (!isfinite(weight1)) weight1 = 0.0f;
  // All lanes remain active. Scores are nonnegative after softmax.
  float selected_sum = 0.0f;
  float mine = 0.0f;
  int expert = 0;
#pragma unroll
  for (int rank = 0; rank < 8; ++rank) {
    if (rank >= topk) break;
    float score = fmaxf(weight0, weight1);
#pragma unroll
    for (int d = 32; d > 0; d >>= 1)
      score = fmaxf(score, __shfl_xor_sync(kMask, score, d, kWave));
    const unsigned long long left = __ballot_sync(kMask, weight0 == score);
    const unsigned long long right = __ballot_sync(kMask, weight1 == score);
    int winner = left ? __ffsll(left) - 1 : 63 + __ffsll(right);
    if (lane == rank) {
      mine = score;
      expert = winner;
    }
    selected_sum += score;
    if (winner == lane) weight0 = -1.0f;
    if (winner == lane + 64) weight1 = -1.0f;
  }
  if (lane < topk) {
    if (renormalize && selected_sum > 0.0f) mine *= (1.0f / selected_sum);
    out_weights[lane] = mine;
    out_indices[lane] = static_cast<Index>(expert);
    out_sources[lane] = lane * num_tokens + token;
  }
}

}  // namespace infini::ops::topk_softmax_detail

#endif
