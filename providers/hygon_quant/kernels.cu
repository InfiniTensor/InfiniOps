#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "kernels.h"

namespace hcu {
using B = hip_bfloat16;
constexpr int threads = 256;

__global__ void Quantize(int k, const B* x, int8_t* q, float* s) {
  __shared__ float vmax[threads];
  const int t = threadIdx.x;
  const size_t offset = size_t(blockIdx.x) * k;
  float a = 0;
  for (int j = t; j < k; j += threads)
    a = fmaxf(a, fabsf(float(x[offset + j])));
  vmax[t] = a;
  __syncthreads();
  for (int d = threads / 2; d; d >>= 1) {
    if (t < d) vmax[t] = fmaxf(vmax[t], vmax[t + d]);
    __syncthreads();
  }
  // Match the scalar reciprocal multiply used by torch for / 127. A
  // one-ULP scale difference can change the rounding of half-integers.
  float scale = fmaxf(vmax[0], 1.e-7f) * (1.f / 127.f);
  if (!t) s[blockIdx.x] = scale;
  for (int j = t; j < k; j += threads)
    q[offset + j] = int8_t(nearbyintf(float(x[offset + j]) / scale));
}

__global__ void Dispatch(int width, int k, int e, int first, int cap,
                         const int* ids, const uint4* x, const float* s,
                         int* counts, int* slots, uint4* q, float* scales) {
  const int route = blockIdx.x, id = ids[route] - first;
  if (id < 0 || id >= e) {
    if (!threadIdx.x) slots[route] = -1;
    return;
  }
  __shared__ int pos;
  if (!threadIdx.x) {
    int row = atomicAdd(counts + id, 1);
    pos = id * cap + row;
    slots[route] = pos;
    scales[pos] = s[route / k];
  }
  __syncthreads();
  for (int j = threadIdx.x; j < width; j += threads)
    q[size_t(pos) * width + j] = x[size_t(route / k) * width + j];
}

__global__ void Combine(int h, int k, const float* prob, const int* slots,
                        const B* values, const B* shared, float* out) {
  int row = blockIdx.y, j = blockIdx.x * threads + threadIdx.x;
  if (j >= h) return;
  float sum = 0;
  for (int a = row * k; a < (row + 1) * k; ++a) {
    int pos = slots[a];
    if (pos >= 0) sum += prob[a] * float(values[size_t(pos) * h + j]);
  }
  if (shared) sum += float(shared[row * h + j]);
  out[row * h + j] = sum;
}

__global__ void Dequantize(int n, const int* acc, const float* sx,
                           const float* sw, B* out) {
  int j = blockIdx.x * threads + threadIdx.x;
  if (j < n) {
    size_t p = size_t(blockIdx.y) * n + j;
    out[p] = B(float(acc[p]) * sx[blockIdx.y] * sw[j]);
  }
}

void quantize(hipStream_t stream, int m, int k, const void* x, void* q,
              float* s) {
  Quantize<<<m, threads, 0, stream>>>(k, (const B*)x, (int8_t*)q, s);
}
void dispatch(hipStream_t stream, int m, int h, int k, int e, int first,
              int cap, const int* ids, const void* x, const float* s,
              int* counts, int* slots, void* q, float* scales) {
  Dispatch<<<m * k, threads, 0, stream>>>(h / 16, k, e, first, cap, ids,
                                          (const uint4*)x, s, counts, slots,
                                          (uint4*)q, scales);
}
void combine(hipStream_t stream, int m, int h, int k, const float* prob,
             const int* slots, const void* values, const void* shared,
             float* out) {
  Combine<<<dim3((h + threads - 1) / threads, m), threads, 0, stream>>>(
      h, k, prob, slots, (const B*)values, (const B*)shared, out);
}
void dequantize(hipStream_t stream, int m, int n, const int* acc,
                const float* sx, const float* sw, void* out) {
  Dequantize<<<dim3((n + threads - 1) / threads, m), threads, 0, stream>>>(
      n, acc, sx, sw, (B*)out);
}
}  // namespace hcu
