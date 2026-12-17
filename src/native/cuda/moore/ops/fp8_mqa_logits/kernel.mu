// Small-head adaptation of MooreThreads/vllm-musa
// bcf809f97acc40abb5d23b79b3bae0e1ea33259b,
// csrc/musa/attention/deepseek_v4_indexer_topk.mu. Apache-2.0: LICENSE.
#include <musa_fp8.h>

#include <cmath>

#include "kernel.cuh"

namespace infini::ops {
namespace moore_fp8_mqa_logits_detail {
__device__ inline float Decode(uint8_t byte) {
  __mt_fp8_e4m3 value;
  value.__x = byte;
  return static_cast<float>(value);
}
__global__ void Logits(const uint8_t* q, const uint8_t* kv, const float* scales,
                       const float* weights, const int32_t* start,
                       const int32_t* end, int heads, size_t columns,
                       size_t out_width, bool compressed, bool clean_logits,
                       size_t out_stride, float* out) {
  const size_t row = blockIdx.y;
  const auto lo = static_cast<size_t>(max(0, min(start[row], int(columns))));
  const auto hi = static_cast<size_t>(max(0, min(end[row], int(columns))));
  const size_t offset = compressed ? lo : 0;
  const size_t first = clean_logits || compressed ? 0 : lo;
  const size_t stop =
      clean_logits ? out_width : min(out_width, hi > offset ? hi - offset : 0);
  for (size_t j = first + blockIdx.x * blockDim.x + threadIdx.x; j < stop;
       j += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t col = j + offset;
    if (col < lo || col >= hi) {
      out[row * out_stride + j] = -INFINITY;
      continue;
    }
    float score = 0;
    for (int h = 0; h < heads; ++h) {
      float dot = 0;
      for (int d = 0; d < 128; ++d)
        dot +=
            Decode(q[(row * heads + h) * 128 + d]) * Decode(kv[col * 128 + d]);
      score += fmaxf(dot, 0.0f) * weights[row * heads + h];
    }
    out[row * out_stride + j] = score * scales[col];
  }
}
}  // namespace moore_fp8_mqa_logits_detail
}  // namespace infini::ops
