#pragma once

// Included after d72_lse.cuh in the provider's private namespace.
namespace d72 {
constexpr int threads = 1024;
constexpr int lanes = 8;
constexpr int groups = threads / lanes;
static_assert(width % lanes == 0 && groups == 128);

// Infinite LSE is not a masked-row sentinel in this domain.
__global__ void stage_lse(const float *src, float *dst, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = isinf(src[i]) ? NAN : src[i];
}

// Reuse dQ scratch after the vendor reduction. One 8-lane group scans a row.
__global__ void select_rows(const B *dv, int rows, int *queue) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = index / lanes;
  const int lane = index % lanes;
  int select = 0;
  if (row < rows) {
#pragma unroll
    for (int j = lane; j < width; j += lanes)
      select |= fabsf(float(dv[row * width + j])) >= 2.f;
  }
#pragma unroll
  for (int delta = lanes / 2; delta; delta >>= 1)
    select |= __shfl_xor_sync(~0ULL, select, delta, lanes);
  if (select && lane == 0) queue[1 + atomicAdd(queue, 1)] = row;
}

// BF16 spacing reaches 1/64 at magnitude 2. For rows with such coarse
// gradients, reconstruct P in FP32 and accumulate P^T dO without rounding
// probabilities to BF16. Correct the entire row, including cancellations.
// This is a precision heuristic, not an absolute error guarantee.
__global__ void refine_dv(const B *q, const B *k, const float *lse, const B *grad,
                          B *dv, int n, float scale, const int *queue) {
  const int count = queue[0];
  for (int pos = blockIdx.x; pos < count; pos += gridDim.x) {
    const int row = queue[1 + pos];
    const int tid = threadIdx.x;
    const int base = row * width;
    const int h = row % heads;
    const int lane = tid % lanes, group = tid / lanes;
    constexpr int items = width / lanes;
    float key[items], sums[items] = {};
#pragma unroll
    for (int j = 0; j < items; ++j) key[j] = float(k[base + lane + j * lanes]);
    // All lanes participate in the shuffles, including the final partial tile.
    for (int start = 0; start < n; start += groups) {
      const int t = start + group;
      const int index = (t * heads + h) * width + lane;
      float dot = 0;
#pragma unroll
      for (int j = 0; j < items; ++j)
        if (t < n) dot += float(q[index + j * lanes]) * key[j];
#pragma unroll
      for (int delta = lanes / 2; delta; delta >>= 1)
        dot += __shfl_xor_sync(~0ULL, dot, delta, lanes);
      if (t < n) {
        float p = expf(dot * scale - lse[h * n + t]);
#pragma unroll
        for (int j = 0; j < items; ++j)
          sums[j] += p * float(grad[index + j * lanes]);
      }
    }
    __shared__ float partial[groups][width];
#pragma unroll
    for (int j = 0; j < items; ++j) partial[group][lane + j * lanes] = sums[j];
    __syncthreads();
    for (int active = groups / 2; active >= 16; active >>= 1) {
      for (int i = tid; i < active * width; i += threads)
        partial[i / width][i % width] += partial[active + i / width][i % width];
      __syncthreads();
    }
    if (tid < width) {
      float result = 0;
#pragma unroll
      for (int i = 0; i < 16; ++i) result += partial[i][tid];
      dv[base + tid] = B(result);
    }
    __syncthreads();
  }
}
} // namespace d72
