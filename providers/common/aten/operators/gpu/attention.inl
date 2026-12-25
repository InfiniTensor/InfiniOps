#pragma once
#include "attention.h"
#include "bfloat16.h"
#include <cmath>

namespace infini::ops::aten_ops::gpu {
namespace attention_detail {
// One block per row. Avoid assuming a particular subgroup size.
constexpr int lanes = 128, items = 8;
template<bool Max>
__device__ float reduce(float val) {
  __shared__ float tmp[lanes];
  int i = threadIdx.x;
  tmp[i] = val;
  __syncthreads();
#pragma unroll
  for (int h = lanes / 2; h; h /= 2) {
    if (i < h) tmp[i] = Max ? fmaxf(tmp[i], tmp[i + h]) : tmp[i] + tmp[i + h];
    __syncthreads();
  }
  return tmp[0];
}

// Additive masks require two BF16 rounding points. The packed path instead
// uses FP32 scores and writes the natural-log row statistics.
template<bool Additive, bool Recompute>
__global__ void rows(const Bits *input, const Bits *mask, Bits *prob, float *scores,
                     float *lse, const int *image, int n, int left, int right, float scale) {
  int row = blockIdx.x, i = row % n;
  float x[items], largest = -INFINITY;
#pragma unroll
  for (int k = 0; k < items; ++k) {
    int j = threadIdx.x + k * lanes, p = row * n + j;
    float z = -INFINITY;
    if (j < n) {
      if constexpr (Additive) {
        float scaled = widen(narrow(widen(input[p]) * scale));
        z = widen(narrow(scaled + widen(mask[i * n + j])));
      } else {
        bool visible = (left < 0 || i - j <= left) && (right < 0 || j - i <= right);
        if (visible || (image && image[i] >= 0 && image[i] == image[j]))
          z = scores[p] * scale;
      }
      if constexpr (Recompute) scores[p] = expf(z - lse[row]);
    }
    if constexpr (!Recompute) {
      x[k] = z;
      largest = fmaxf(largest, z);
    }
  }
  if constexpr (Recompute) return;
  largest = reduce<true>(largest);
  float sum = 0;
#pragma unroll
  for (int k = 0; k < items; ++k) {
    x[k] = expf(x[k] - largest);
    sum += x[k];
  }
  sum = reduce<false>(sum);
  if (!Additive && threadIdx.x == 0) lse[row] = largest + logf(sum);
#pragma unroll
  for (int k = 0; k < items; ++k) {
    int j = threadIdx.x + k * lanes, p = row * n + j;
    if (j < n) {
      float v = x[k] / sum;
      scores[p] = v;
      if constexpr (Additive) prob[p] = narrow(v);
    }
  }
}

template<bool Additive>
__global__ void vjp(float *dp, const float *p, const Bits *dy, Bits *dx, int n, float scale) {
  float g[items], prob[items], dot = 0;
#pragma unroll
  for (int k = 0; k < items; ++k) {
    int j = threadIdx.x + k * lanes, i = blockIdx.x * n + j;
    if (j < n) {
      g[k] = Additive ? widen(dy[i]) : dp[i];
      prob[k] = p[i];
      dot += g[k] * prob[k];
    }
  }
  dot = reduce<false>(dot);
#pragma unroll
  for (int k = 0; k < items; ++k) {
    int j = threadIdx.x + k * lanes, i = blockIdx.x * n + j;
    if (j < n) {
      float d = (g[k] - dot) * prob[k];
      if constexpr (Additive) dx[i] = narrow(widen(narrow(d)) * scale);
      else dp[i] = d * scale;
    }
  }
}
} // namespace attention_detail

void masked(const void *input, const void *mask, void *prob, void *p32, int count,
            int n, float scale, bool backward) {
  auto x = static_cast<const Bits *>(input);
  auto y = static_cast<Bits *>(prob);
  auto p = static_cast<float *>(p32);
  if (backward)
    attention_detail::vjp<true><<<count, attention_detail::lanes, 0, GPU_STREAM()>>>(
        nullptr, p, x, y, n, scale);
  else
    attention_detail::rows<true, false><<<count, attention_detail::lanes, 0, GPU_STREAM()>>>(
        x, static_cast<const Bits *>(mask), y, p, nullptr, nullptr, n, 0, 0, scale);
  GPU_CHECK();
}

void normalize(float *scores, float *lse, const int *image, int count, int n,
               int left, int right, float scale, bool backward) {
  if (backward)
    attention_detail::rows<false, true><<<count, attention_detail::lanes, 0, GPU_STREAM()>>>(
        nullptr, nullptr, nullptr, scores, lse, image, n, left, right, scale);
  else
    attention_detail::rows<false, false><<<count, attention_detail::lanes, 0, GPU_STREAM()>>>(
        nullptr, nullptr, nullptr, scores, lse, image, n, left, right, scale);
  GPU_CHECK();
}

void softmax_grad(float *dp, const float *p, int count, int n, float scale) {
  attention_detail::vjp<false><<<count, attention_detail::lanes, 0, GPU_STREAM()>>>(
      dp, p, nullptr, nullptr, n, scale);
  GPU_CHECK();
}
} // namespace infini::ops::aten_ops::gpu
