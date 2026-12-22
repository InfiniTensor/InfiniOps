#pragma once

// Based on nameisyui's Moore VocabParallelArgmaxInfinilm (8e97949).
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "base/vocab_parallel_argmax_infinilm.h"

namespace infini::ops::ilu_vocab_argmax {

static __global__ void Pack(const float* logits, const int64_t* indices,
                            size_t rows, size_t width, size_t ranks,
                            size_t rank, float2* pairs) {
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

static __global__ void Select(const float2* pairs, size_t rows, size_t ranks,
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

}  // namespace infini::ops::ilu_vocab_argmax

namespace infini::ops {

template <>
class Operator<VocabParallelArgmaxInfinilm, Device::Type::kIluvatar>
    : public VocabParallelArgmaxInfinilm {
 public:
  using VocabParallelArgmaxInfinilm::VocabParallelArgmaxInfinilm;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor logits, const Tensor indices, const int64_t rank,
                  Tensor candidates) const override {
    const auto count = candidates.size(0) * candidates.size(1);
    if (!count) return;
    ilu_vocab_argmax::Pack<<<(count + 127) / 128, 128, 0,
                             static_cast<cudaStream_t>(stream_)>>>(
        static_cast<const float*>(logits.data()),
        static_cast<const int64_t*>(indices.data()), logits.size(0),
        logits.size(1), candidates.size(1), rank,
        static_cast<float2*>(candidates.data()));
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Iluvatar vocabulary argmax launch failed");
  }

  void operator()(const Tensor candidates, const int64_t width,
                  Tensor out) const override {
    if (!out.numel()) return;
    ilu_vocab_argmax::Select<<<(out.numel() + 127) / 128, 128, 0,
                               static_cast<cudaStream_t>(stream_)>>>(
        static_cast<const float2*>(candidates.data()), out.numel(),
        candidates.size(1), width, static_cast<int64_t*>(out.data()));
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Iluvatar vocabulary argmax launch failed");
  }
};

}  // namespace infini::ops
