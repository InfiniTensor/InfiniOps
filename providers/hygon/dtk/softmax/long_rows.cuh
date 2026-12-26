#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cub/block/block_reduce.cuh>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <stdexcept>

extern "C" int hipStreamGetDevice(void *, int *);

namespace infini::ops::hygon::softmax_rows {
constexpr unsigned width = 4096;
constexpr unsigned threads = 256;

inline bool owns_stream(void *stream, int device) {
  int owner = -1;
  return stream && hipStreamGetDevice(stream, &owner) == 0 && owner == device;
}

__device__ inline float load(float x) { return x; }
__device__ inline float load(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ inline void store(float &out, float x) { out = x; }
__device__ inline void store(__nv_bfloat16 &out, float x) { out = __float2bfloat16_rn(x); }

struct Maximum {
  __device__ float operator()(float a, float b) const { return a > b ? a : b; }
};

// Keep the same CUB reductions as the pinned forward. Max and sum have
// independent scratch space because the broadcast barrier precedes its read.
template <bool Max>
__device__ __forceinline__ float forward_reduce(float x) {
  using Reduce = cub::BlockReduce<float, threads>;
  __shared__ typename Reduce::TempStorage scratch;
  __shared__ float result;
  if constexpr (Max)
    x = Reduce(scratch).Reduce(x, Maximum{});
  else
    x = Reduce(scratch).Sum(x);
  if (!threadIdx.x) result = x;
  __syncthreads();
  return result;
}

// Reproduce the original 128,64,...,1 tree. Reducing neighbouring lanes
// before combining the four 64-lane groups can erase small residuals.
__device__ __forceinline__ float backward_sum(float x) {
  __shared__ float partial[threads];
  const unsigned lane = threadIdx.x;
  partial[lane] = x;
  __syncthreads();
#pragma unroll
  for (unsigned step = threads / 2; step >= 32; step >>= 1) {
    if (lane < step) partial[lane] += partial[lane + step];
    __syncthreads();
  }
  x = partial[lane % 32];
#pragma unroll
  for (int step = 16; step; step >>= 1)
    x += __shfl_xor(x, step, 32);
  return x;
}

template <bool Backward, class T>
__global__ void __launch_bounds__(threads) rows(const T *input, const T *grad,
                                               T *__restrict__ output, unsigned count) {
  const unsigned row = blockIdx.x + blockIdx.y * gridDim.x;
  if (row >= count) return;
  const auto base = std::size_t(row) * width + threadIdx.x;
  constexpr int n = width / threads;
  float values[n], dy[n];
  float acc = Backward ? 0.f : -FLT_MAX;
  // Each thread owns exactly the same ordered subsequence as the SDK.
#pragma unroll
  for (int i = 0; i < n; ++i) {
    const auto j = base + i * threads;
    values[i] = load(input[j]);
    if constexpr (Backward) {
      dy[i] = load(grad[j]);
      acc += dy[i] * values[i];
    } else {
      acc = Maximum{}(acc, values[i]);
    }
  }
  if constexpr (Backward) {
    const float sum = backward_sum(acc);
#pragma unroll
    for (int i = 0; i < n; ++i)
      store(output[base + i * threads], values[i] * (dy[i] - sum));
  } else {
    const float peak = forward_reduce<true>(acc);
    acc = 0.f;
#pragma unroll
    for (int i = 0; i < n; ++i) {
      values[i] = expf(values[i] - peak);
      acc += values[i];
    }
    const float sum = forward_reduce<false>(acc);
#pragma unroll
    for (int i = 0; i < n; ++i)
      store(output[base + i * threads], values[i] / sum);
  }
}

template <bool Backward, class T>
void launch(cudaStream_t stream, unsigned count, const void *input, const void *grad, const void *out) {
  // Balance both dimensions, including exactly 65536 rows on a 65535-wide grid.
  const unsigned y = 1 + (count - 1) / 65535;
  const unsigned x = 1 + (count - 1) / y;
  rows<Backward, T><<<dim3(x, y), threads, 0, stream>>>(
      static_cast<const T *>(input), static_cast<const T *>(grad),
      static_cast<T *>(const_cast<void *>(out)), count);
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
} // namespace infini::ops::hygon::softmax_rows
