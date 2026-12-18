#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace infini::ops::gated_pair_pool {

// Read every previous chunk's carry before replacing any of them. A run
// beginning on an odd position can both consume and replace the same slot.
template <bool Save>
__global__ void Run(const float* values, const float* gates, const int* slots,
                    const int* positions, float* state, float* out, int n,
                    int width, int capacity) {
  const int row = blockIdx.x;
  const int slot = slots[row];
  const int pos = positions[row];
  const bool live = slot >= 0 && slot < capacity && pos >= 0;
  const int64_t base = int64_t(row) * width;
  const int64_t carry = int64_t(slot) * 2 * width;
  if constexpr (Save) {
    if (!live || (pos & 1) || (row + 1 < n && slots[row + 1] == slot)) return;
    for (int64_t j = threadIdx.x; j < width; j += blockDim.x) {
      state[carry + j] = values[base + j];
      state[carry + width + j] = gates[base + j];
    }
  } else {
    const bool previous = row && slots[row - 1] == slot;
    for (int64_t j = threadIdx.x; j < width; j += blockDim.x) {
      float result = 0;
      if (live && (pos & 1)) {
        const float a =
            previous ? gates[base - width + j] : state[carry + width + j];
        const float b = gates[base + j];
        const float m = fmaxf(a, b);
        const float p = expf(a - m), q = expf(b - m);
        const float x = previous ? values[base - width + j] : state[carry + j];
        const float inv = 1.f / (p + q);
        result = x * (p * inv) + values[base + j] * (q * inv);
      }
      out[base + j] = result;
    }
  }
}
}  // namespace infini::ops::gated_pair_pool
