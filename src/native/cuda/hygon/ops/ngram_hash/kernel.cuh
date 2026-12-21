#pragma once
#include <cuda_runtime.h>

#include <cub/block/block_reduce.cuh>

#include "native/cuda/hygon/caster.cuh"
namespace infini::ops::ngram_hash {
template <class Id>
__global__ void Context(const Id* tokens, const int* slots, const int* pos,
                        const int* vocab, int64_t size, int64_t pad,
                        const int* history, int64_t capacity, int* context,
                        int64_t rows, int64_t n) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows;
       i += int64_t(gridDim.x) * blockDim.x) {
    int slot = slots[i];
    bool live = slot >= 0 && slot < capacity && pos[i] >= 0;
    int64_t from = i;
    for (int64_t j = 0; j < n; ++j) {
      int v = vocab[pad];
      if (live && j <= pos[i]) {
        if (from >= 0 && slots[from] == slot) {
          int64_t id = tokens[from--];
          if (id >= 0 && id < size) v = vocab[id];
        } else {
          v = history[int64_t(slot) * (n - 1) + j - (i - from)];
        }
      }
      context[i * n + j] = v;
    }
  }
}
// All reads of old slots must complete before updating the last token per run.
static __global__ void Hash(const int* slots, const int* positions,
                            const int* context, const int64_t* multipliers,
                            const int64_t* primes, const int64_t* offsets,
                            int* history, int64_t* out, int64_t capacity,
                            int64_t rows, int64_t order, int64_t heads,
                            int64_t count) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(gridDim.x) * blockDim.x) {
    int64_t cols = (order - 1) * heads, col = i % cols, row = i / cols % rows,
            layer = i / cols / rows;
    int slot = slots[row];
    if (slot < 0 || slot >= capacity || positions[row] < 0) {
      out[i] = -1;
      continue;
    }
    const int* ctx = context + row * order;
    uint64_t value = 0;
    for (int64_t j = 0; j < 2 + col / heads; ++j)
      value ^= uint64_t(ctx[j]) * multipliers[layer * order + j];
    int64_t index = layer * cols + col, mod = primes[index];
    out[i] = mod > 0 ? int64_t(value % mod) + offsets[index] : -1;
    if (!layer && col < order - 1 &&
        (row + 1 == rows || slots[row + 1] != slot))
      history[int64_t(slot) * (order - 1) + col] = ctx[col];
  }
}
}  // namespace infini::ops::ngram_hash
