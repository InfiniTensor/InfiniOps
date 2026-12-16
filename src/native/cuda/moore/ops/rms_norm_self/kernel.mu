#include "kernel.cuh"

namespace infini::ops {

namespace moore_rms_norm_self_detail {

__global__ void WarpNormalize(const __mt_bfloat16* input, __mt_bfloat16* out,
                              size_t rows, size_t dim, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x) * 8 + threadIdx.x / 32;
  if (row >= rows) return;
  const auto lane = threadIdx.x % 32;
  float sum = 0;
  for (size_t d = lane; d < dim; d += 32) {
    const float x = __bfloat162float(input[row * dim + d]);
    sum += __bfloat162float(__float2bfloat16_rn(x * x));
  }
  for (int step = 16; step; step >>= 1)
    sum += __shfl_xor_sync(0xffffffffu, sum, step);
  const float mean = __bfloat162float(__float2bfloat16_rn(sum / dim));
  const float variance = __bfloat162float(__float2bfloat16_rn(mean + eps));
  const float factor = __bfloat162float(__float2bfloat16_rn(rsqrtf(variance)));
  for (size_t d = lane; d < dim; d += 32)
    out[row * dim + d] =
        __float2bfloat16_rn(__bfloat162float(input[row * dim + d]) * factor);
}

__global__ void Normalize(const __mt_bfloat16* input, __mt_bfloat16* out,
                          size_t dim, float eps) {
  const auto row = static_cast<size_t>(blockIdx.x) * dim;
  const auto lane = threadIdx.x;
  __shared__ float sums[256];
  float sum = 0;
  for (size_t i = lane; i < dim; i += blockDim.x) {
    const float value = __bfloat162float(input[row + i]);
    sum += __bfloat162float(__float2bfloat16_rn(value * value));
  }
  sums[lane] = sum;
  __syncthreads();
  for (int stride = 128; stride >= 32; stride /= 2) {
    if (lane < stride) sums[lane] += sums[lane + stride];
    __syncthreads();
  }
  if (lane < 32) {
    float total = sums[lane];
    for (int stride = 16; stride; stride /= 2)
      total += __shfl_down_sync(0xffffffffu, total, stride);
    if (!lane) {
      const float mean = __bfloat162float(__float2bfloat16_rn(total / dim));
      const float variance = __bfloat162float(__float2bfloat16_rn(mean + eps));
      sums[0] = __bfloat162float(__float2bfloat16_rn(rsqrtf(variance)));
    }
  }
  __syncthreads();
  const float inv = sums[0];
  for (size_t i = lane; i < dim; i += blockDim.x)
    out[row + i] = __float2bfloat16_rn(__bfloat162float(input[row + i]) * inv);
}

}  // namespace moore_rms_norm_self_detail

}  // namespace infini::ops
