#include "kernel.cuh"

namespace infini::ops::moore_vocab_parallel_argmax_detail {

__global__ void Pack(const float* logits, const int64_t* indices, size_t rows,
                     size_t width, size_t ranks, size_t rank, float2* pairs) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * ranks) return;
  const size_t row = i / ranks;
  float2 pair{0.f, 0.f};
  if (i % ranks == rank) {
    const auto id = indices[row];
    pair = {logits[row * width + id], static_cast<float>(id)};
  }
  pairs[i] = pair;
}

__global__ void Select(const float2* pairs, size_t rows, size_t ranks,
                       int64_t width, int64_t* out) {
  const size_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  pairs += row * ranks;
  auto best = pairs[0];
  int64_t shard = 0;
  for (size_t r = 1; r < ranks; ++r) {
    const auto next = pairs[r];
    // Match Argmax's first-index tie break and NaN precedence.
    if (next.x > best.x || (isnan(next.x) && !isnan(best.x))) {
      best = next;
      shard = r;
    }
  }
  out[row] = shard * width + static_cast<int64_t>(best.y);
}

}  // namespace infini::ops::moore_vocab_parallel_argmax_detail
