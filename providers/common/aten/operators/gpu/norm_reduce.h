#pragma once

namespace infini::ops::aten_ops::gpu::norm_detail {
// Each reduction slot has its own shared storage, so a second
// reduction cannot clobber data still being read by another wave.
template<int Threads, int Slot = 0>
__device__ __forceinline__ float block_sum(float v) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
  // DTK can use a 64-wide wave. Use the entire block for the reduction.
  __shared__ float tile[Threads];
  const int i = threadIdx.x;
  tile[i] = v;
  __syncthreads();
#pragma unroll
  for (int h = Threads / 2; h; h /= 2) {
    if (i < h) tile[i] += tile[i + h];
    __syncthreads();
  }
  return tile[0];
#else
  __shared__ float sums[Threads / 32];
#pragma unroll
  for (int step = 16; step; step >>= 1) {
#if defined(__CUDA_ARCH__) || defined(__CUDACC__)
    v += __shfl_xor_sync(0xffffffffu, v, step, 32);
#else
    v += __shfl_xor_sync(~0ULL, v, step, 32);
#endif
  }
  if (!(threadIdx.x & 31)) sums[threadIdx.x >> 5] = v;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < Threads / 32; ++j) total += sums[j];
  return total;
#endif
}

} // namespace infini::ops::aten_ops::gpu::norm_detail
