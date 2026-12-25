#include "attention.h"
#include <hip/hip_runtime.h>
#include <c10/hip/HIPStream.h>
#include <stdexcept>

namespace infini::ops::aten_ops::dtk {
namespace {
constexpr int threads = 256, width = 4096, items = width / threads;

template<bool Max>
__device__ float reduce(float x) {
  __shared__ float partial[threads / 64];
  for (int d = 32; d; d >>= 1) {
    float y = __shfl_xor(x, d, 64);
    x = Max ? fmaxf(x, y) : x + y;
  }
  if (threadIdx.x % 64 == 0) partial[threadIdx.x / 64] = x;
  __syncthreads();
  x = partial[0];
#pragma unroll
  for (int i = 1; i < threads / 64; ++i)
    x = Max ? fmaxf(x, partial[i]) : x + partial[i];
  return x;
}

template<bool Reverse>
__global__ void normalize_rows(float *scores, float *lse, int64_t head_stride,
                               int64_t row_stride, float scale) {
  float *row = scores + (blockIdx.y * gridDim.x + blockIdx.x) * width + threadIdx.x;
  float *saved = lse + blockIdx.y * head_stride + blockIdx.x * row_stride;
  if constexpr (Reverse) {
    float offset = *saved;
#pragma unroll
    for (int i = 0; i < items; ++i)
      row[i * threads] = expf(row[i * threads] * scale - offset);
  } else {
    float data[items], largest = -INFINITY, sum = 0;
#pragma unroll
    for (int i = 0; i < items; ++i) {
      data[i] = row[i * threads] * scale;
      largest = fmaxf(largest, data[i]);
    }
    largest = reduce<true>(largest);
#pragma unroll
    for (int i = 0; i < items; ++i) {
      data[i] = expf(data[i] - largest);
      sum += data[i];
    }
    sum = reduce<false>(sum);
    if (threadIdx.x == 0) *saved = largest + logf(sum);
#pragma unroll
    for (int i = 0; i < items; ++i) row[i * threads] = data[i] / sum;
  }
}

__global__ void gradient_rows(float *dp, const float *p, float scale) {
  int start = blockIdx.x * width + threadIdx.x;
  float g[items], prob[items], dot = 0;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    g[i] = dp[start + i * threads];
    prob[i] = p[start + i * threads];
    dot += g[i] * prob[i];
  }
  dot = reduce<false>(dot);
#pragma unroll
  for (int i = 0; i < items; ++i)
    dp[start + i * threads] = (g[i] - dot) * prob[i] * scale;
}

void check_launch() {
  auto result = hipGetLastError();
  if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}
} // namespace

void normalize(float *scores, float *lse, int64_t head_stride, int64_t row_stride,
               int heads, int rows, float scale, bool reverse) {
  auto stream = c10::hip::getCurrentHIPStream().stream();
  dim3 grid(rows, heads);
  if (reverse)
    normalize_rows<true><<<grid, threads, 0, stream>>>(scores, lse, head_stride, row_stride, scale);
  else
    normalize_rows<false><<<grid, threads, 0, stream>>>(scores, lse, head_stride, row_stride, scale);
  check_launch();
}

void gradient(float *dp, const float *p, int rows, float scale) {
  auto stream = c10::hip::getCurrentHIPStream().stream();
  gradient_rows<<<rows, threads, 0, stream>>>(dp, p, scale);
  check_launch();
}
} // namespace infini::ops::aten_ops::dtk
