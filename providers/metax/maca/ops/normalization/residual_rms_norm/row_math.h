#pragma once

#include "../../../common/primary_handle.h"
#include "../../../stream_context.h"

namespace infini::ops::metax::residual {
using Bits = unsigned short;

inline bool supported_shape(std::size_t rows, std::size_t width) {
  return rows && rows <= 1024 && ((width && width <= 128) || width == 2560 || width == 4096);
}

__device__ __forceinline__ float widen(Bits x) {
  return __uint_as_float(unsigned(x) << 16);
}

// The standalone MACA Add canonicalizes BF16 NaNs differently from
// normalization. Preserve the payload at each observable rounding point.
template<Bits NaN = 0x7fc0u>
__device__ __forceinline__ Bits narrow(float x) {
  const unsigned u = __float_as_uint(x);
  return (u & 0x7fffffffu) > 0x7f800000u ? NaN : Bits((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template<int Threads>
__device__ __forceinline__ float row_sum(float v) {
  // Preserve the 32-lane tree and sequential FP32 sum of warp totals.
  __shared__ float sums[Threads / 32];
#pragma unroll
  for (int step = 16; step; step >>= 1)
    v += __shfl_xor_sync(~0ULL, v, step, 32);
  if (!(threadIdx.x & 31)) sums[threadIdx.x >> 5] = v;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < Threads / 32; ++i) total += sums[i];
  return total;
}

inline void check_launch() {
  const auto error = mcGetLastError();
  if (error != mcSuccess) throw std::runtime_error(mcGetErrorString(error));
}
} // namespace infini::ops::metax::residual
