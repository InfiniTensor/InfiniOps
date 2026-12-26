#pragma once

#include "../training_backend.h"
#include <cmath>

namespace infini::ops::metax::softmax {

constexpr unsigned width = 4096;

inline bool long_row(const Tensor &x) {
  return x.numel() && x.size(x.ndim() - 1) == width &&
         (x.dtype() == DataType::kFloat32 || x.dtype() == DataType::kBFloat16);
}

// Balance both grid axes so 65536 rows need no padding. The provider bounds
// rows by 65535^2 before preparation.
inline dim3 grid(std::size_t rows) {
  const unsigned y = (rows + 65534) / 65535;
  return dim3((rows + y - 1) / y, y);
}

template<bool Maximum>
__device__ __forceinline__ float combine(float a, float b) {
  if constexpr (Maximum) return fmaxf(a, b);
  return a + b;
}

// One partial per wave. Every wave finishes the reduction independently.
// Separate storage for max and sum avoids a barrier before the second write.
template<unsigned Threads, bool Maximum = false>
__device__ __forceinline__ float reduce(float value) {
  constexpr unsigned lanes = 64, waves = Threads / lanes;
  static_assert(width % Threads == 0);
  static_assert(Threads % lanes == 0 && waves <= lanes && !(waves & (waves - 1)));
  __shared__ float partial[waves];
#pragma unroll
  for (int step = lanes / 2; step; step /= 2)
    value = combine<Maximum>(value, __shfl_xor_sync(~0ULL, value, step, lanes));
  if constexpr (waves == 1) return value;
  if (threadIdx.x % lanes == 0) partial[threadIdx.x / lanes] = value;
  __syncthreads();
  value = partial[threadIdx.x % waves];
#pragma unroll
  for (int step = waves / 2; step; step /= 2)
    value = combine<Maximum>(value, __shfl_xor_sync(~0ULL, value, step, lanes));
  return value;
}

} // namespace infini::ops::metax::softmax
