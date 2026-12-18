#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cub/block/block_scan.cuh>
namespace infini::ops::ragged_topk {
constexpr int kThreads = 256;
struct Row {
  const float* scores;
  const int* blocks;
  int length, width, block;
  bool publish;
  __device__ int64_t position(int i) const {
    return blocks ? int64_t(blocks[i / block]) * block + i % block : i;
  }
  __device__ unsigned key(int i) const {
    float score;
    if (publish) {
      const int first = i * block;
      if (first >= length) return 0;
      if (length - first <= block) return 0xffffffffu;
      score = -INFINITY;
      for (int j = 0; j < block; ++j) score = fmaxf(score, scores[first + j]);
    } else {
      auto p = position(i);
      if (p < 0 || p >= length) return 0;
      score = scores[i];
    }
    if (!(score > -INFINITY)) return 0;
    unsigned bits = score == 0 ? 0 : __float_as_uint(score);
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
  }
};

// Four radix passes find the cutoff without allocating a full sorted array.
// Scan columns in order to resolve ties and compact valid positions.
static __global__ void Select(const float* logits, const int* lengths,
                              const int* ids, int block, bool publish, int* out,
                              int width, int k) {
  const int t = threadIdx.x;
  const int64_t r = blockIdx.x;
  const int blocks = (int64_t(width) + block - 1) / block;
  const int length = max(0, ids ? lengths[r] : min(lengths[r], width));
  const int n = publish ? (int64_t(length) + block - 1) / block
                : ids   ? width
                        : length;
  Row row{width ? logits + r * width : logits,
          ids ? ids + r * blocks : nullptr,
          length,
          width,
          block,
          publish};
  out += r * k;
  __shared__ int hist[256], need, done;
  __shared__ unsigned cutoff;
  if (!t) {
    cutoff = 0;
    need = k;
    done = 0;
  }
  __syncthreads();
  unsigned mask = 0;
  if (n > k) {
    for (int shift = 24; shift >= 0; shift -= 8) {
      hist[t] = 0;
      __syncthreads();
      for (int64_t i = t; i < n; i += kThreads) {
        unsigned key = row.key(i);
        if (key && (key & mask) == cutoff)
          atomicAdd(&hist[(key >> shift) & 255], 1);
      }
      __syncthreads();
      if (!t) {
        int d = 255;
        while (d >= 0 && hist[d] < need) need -= hist[d--];
        if (d < 0)
          done = 1;
        else
          cutoff |= unsigned(d) << shift;
      }
      __syncthreads();
      if (done) break;
      mask |= 255u << shift;
    }
  }
  using Scan = cub::BlockScan<int, kThreads>;
  __shared__ typename Scan::TempStorage storage;
  int written = 0, ties = 0;
  for (int64_t start = 0; start < n; start += kThreads) {
    int64_t i = start + t;
    unsigned key = i < n ? row.key(i) : 0;
    int before, count;
    bool equal = key && key == cutoff;
    Scan(storage).ExclusiveSum(int(equal), before, count);
    __syncthreads();
    bool take = key > cutoff || (equal && ties + before < need);
    ties += count;
    Scan(storage).ExclusiveSum(int(take), before, count);
    __syncthreads();
    if (take && written + before < k)
      out[written + before] = publish ? i : row.position(i);
    written += count;
  }
  for (int64_t i = int64_t(written) + t; i < k; i += kThreads) out[i] = -1;
}
}  // namespace infini::ops::ragged_topk
