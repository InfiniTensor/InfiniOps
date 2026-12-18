#pragma once
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include <cub/block/block_reduce.cuh>
namespace infini::ops::sqrt_softplus {
struct Candidate {
  float rank;
  int id;
};
struct Best {
  __device__ Candidate operator()(Candidate a, Candidate b) const {
    if (isnan(a.rank) != isnan(b.rank)) return isnan(a.rank) ? a : b;
    if (a.rank > b.rank) return a;
    if (b.rank > a.rank) return b;
    return a.id < b.id ? a : b;
  }
};
__device__ inline float Score(float x) {
  return sqrtf(x > 20.f ? x : log1pf(expf(x)));
}

template <int Threads, int Items>
__global__ void Route(const float* logits, const float* bias, float* weights,
                      int* ids, int experts, int k, bool normalize,
                      float multiplier) {
  using Reduce = cub::BlockReduce<Candidate, Threads>;
  __shared__ typename Reduce::TempStorage storage;
  __shared__ Candidate chosen;
  const int lane = threadIdx.x;
  logits += int64_t(blockIdx.x) * experts;
  ids += int64_t(blockIdx.x) * k;
  weights += int64_t(blockIdx.x) * k;
  Candidate local[Items];
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    int i = lane + j * Threads;
    local[j] = i < experts ? Candidate{Score(logits[i]) + bias[i], i}
                           : Candidate{-INFINITY, INT_MAX};
  }
  float sum = 0;
  for (int h = 0; h < k; ++h) {
    Candidate best = local[0];
#pragma unroll
    for (int j = 1; j < Items; ++j) best = Best{}(best, local[j]);
    auto winner = Reduce(storage).Reduce(best, Best{});
    if (!lane) {
      chosen = winner;
      ids[h] = winner.id;
      weights[h] = Score(logits[winner.id]);
      sum += weights[h];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
      if (chosen.id == local[j].id) local[j] = {-INFINITY, INT_MAX};
    __syncthreads();
  }
  if (!lane)
    for (int h = 0; h < k; ++h) {
      float w = weights[h];
      if (normalize) w /= sum + 1.e-20f;
      weights[h] = w * multiplier;
    }
}
}  // namespace infini::ops::sqrt_softplus
