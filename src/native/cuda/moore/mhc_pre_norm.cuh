#ifndef INFINI_OPS_MOORE_MHC_PRE_NORM_CUH_
#define INFINI_OPS_MOORE_MHC_PRE_NORM_CUH_

#include <musa_bf16.h>
#include <musa_runtime.h>

namespace infini::ops::mhc_detail {

__device__ __forceinline__ float WarpSum(float value) {
  for (int step = 16; step; step >>= 1)
    value += __shfl_xor_sync(0xffffffffu, value, step);
  return value;
}

// Keep Sinkhorn in warp registers; only the layer-input norm uses a block
// reduction. Preserve BF16 layer-input rounding before weighted RMSNorm.
template <int Splits, int Threads>
__global__ void PreNorm(const float* mul, const float* squares,
                        const float* scale, const float* base,
                        const __mt_bfloat16* residual,
                        const __mt_bfloat16* weight, __mt_bfloat16* out,
                        float* post, float* comb, size_t tokens, size_t hidden,
                        float rms_eps, float hc_eps, int iters,
                        float norm_eps) {
  const size_t t = blockIdx.x, thread = threadIdx.x;
  const int lane = thread % 32, warp = thread / 32;
  __shared__ float pre[4], sums[Threads / 32], inverse;
  extern __shared__ float values[];
  float mix = 0;
  if (warp == 0) {
    const float square =
        WarpSum(lane < Splits ? squares[lane * tokens + t] : 0);
    const float factor = rsqrtf(square / (4 * hidden) + rms_eps);
    if (lane < 24) {
#pragma unroll
      for (int s = 0; s < Splits; ++s) mix += mul[(s * tokens + t) * 24 + lane];
      mix *= factor;
    }
    if (lane < 4)
      pre[lane] = 1.0f / (1.0f + expf(-(mix * scale[0] + base[lane]))) + hc_eps;
    if (lane >= 4 && lane < 8)
      post[t * 4 + lane - 4] =
          2.0f / (1.0f + expf(-(mix * scale[1] + base[lane])));
  }
  __syncthreads();
  if (warp == 0) {
    float matrix = __shfl_sync(0xffffffffu, mix, (lane + 8) & 31);
    matrix = matrix * scale[2] + base[8 + (lane & 15)];
    float maximum = fmaxf(matrix, __shfl_xor_sync(0xffffffffu, matrix, 1));
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2));
    matrix = expf(matrix - maximum);
    float total = matrix + __shfl_xor_sync(0xffffffffu, matrix, 1);
    total += __shfl_xor_sync(0xffffffffu, total, 2);
    matrix = matrix / total + hc_eps;
    for (int iteration = 0; iteration < iters; ++iteration) {
      total = matrix + __shfl_xor_sync(0xffffffffu, matrix, 4);
      total += __shfl_xor_sync(0xffffffffu, total, 8);
      matrix /= total + hc_eps;
      if (iteration + 1 < iters) {
        total = matrix + __shfl_xor_sync(0xffffffffu, matrix, 1);
        total += __shfl_xor_sync(0xffffffffu, total, 2);
        matrix /= total + hc_eps;
      }
    }
    if (lane < 16) comb[t * 16 + lane] = matrix;
  } else {
    // Overlap Sinkhorn with the residual projection. Keep the original
    // logical warp indices so the RMS reduction order stays unchanged.
    for (int w = warp - 1; w < Threads / 32; w += Threads / 32 - 1) {
      float square = 0;
      for (size_t h = w * 32 + lane; h < hidden; h += Threads) {
        float value = 0;
        for (int j = 0; j < 4; ++j)
          value +=
              pre[j] * __bfloat162float(residual[(t * 4 + j) * hidden + h]);
        value = __bfloat162float(__float2bfloat16_rn(value));
        values[h] = value;
        square += value * value;
      }
      square = WarpSum(square);
      if (!lane) sums[w] = square;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const float square = WarpSum(lane < Threads / 32 ? sums[lane] : 0);
    if (!lane) inverse = rsqrtf(square / hidden + norm_eps);
  }
  __syncthreads();
  for (size_t h = thread; h < hidden; h += blockDim.x)
    out[t * hidden + h] =
        __float2bfloat16_rn(values[h] * __bfloat162float(weight[h]) * inverse);
}

}  // namespace infini::ops::mhc_detail

#endif
