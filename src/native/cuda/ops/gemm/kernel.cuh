#pragma once

#include "native/cuda/load_packed.cuh"

namespace infini::ops::small_rows {

// One CTA per output column. Reuse each vector of B across both rows,
// and complete the reduction locally instead of launching split-K.
template <typename B, int M, int K, int Threads>
__global__ void gemv(const B* a, const B* b, B* y, int n) {
  static_assert(K % (Threads * 8) == 0 && (Threads == 256 || Threads == 512));
  int col = blockIdx.x, tid = threadIdx.x;
  float acc[M] = {};
#pragma unroll
  for (int j = 0; j < K / (Threads * 8); ++j) {
    int i = j * Threads + tid;
    uint4 w = reinterpret_cast<const uint4*>(b + col * K)[i];
    for (int r = 0; r < M; ++r) {
      uint4 x = reinterpret_cast<const uint4*>(a + r * K)[i];
      for (int k = 0; k < 8; ++k)
        acc[r] = fmaf(float(reinterpret_cast<B*>(&w)[k]),
                      float(reinterpret_cast<B*>(&x)[k]), acc[r]);
    }
  }
  __shared__ float partial[M][Threads / 32];
  for (int r = 0; r < M; ++r) {
    for (int d = 16; d; d >>= 1)
      acc[r] += __shfl_down_sync(0xffffffff, acc[r], d);
    if (tid % 32 == 0) partial[r][tid / 32] = acc[r];
  }
  __syncthreads();
  if (tid < 32) {
    for (int r = 0; r < M; ++r) {
      float s = tid < Threads / 32 ? partial[r][tid] : 0.f;
      for (int d = Threads / 64; d; d >>= 1)
        s += __shfl_down_sync(0xffffffff, s, d);
      if (!tid) y[r * n + col] = B(s);
    }
  }
}

}  // namespace infini::ops::small_rows
