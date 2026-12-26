#pragma once

// Included inside the provider's private namespace. Only for one packed,
// unmasked, dense BF16 sequence with matching Q/K/V heads.
namespace d72 {
using B = __maca_bfloat16;
constexpr int width = 72;
constexpr int heads = 16;

// For an undefined unmasked softmax the library can write NaN for +inf
// logits. Only revisit exceptional rows to distinguish this from NaN inputs.
__global__ void save_lse(const B *q, const B *k, const float *src, float *dst, int n, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * heads) return;
  float y = src[i];
  if (!isfinite(y)) {
    const int h = i / n;
    const B *query = q + ((i % n) * heads + h) * width;
    float maximum = -INFINITY;
    for (int row = 0; row < n; ++row) {
      const B *key = k + (row * heads + h) * width;
      float score = 0;
      for (int d = 0; d < width; ++d)
        score += float(query[d]) * float(key[d]);
      score *= scale;
      if (isnan(score)) {
        maximum = score;
        break;
      }
      maximum = fmaxf(score, maximum);
    }
    if (!isfinite(maximum)) y = maximum;
  }
  dst[i] = y;
}
} // namespace d72
