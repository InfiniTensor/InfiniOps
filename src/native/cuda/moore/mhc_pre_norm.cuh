#ifndef INFINI_OPS_MOORE_MHC_PRE_NORM_CUH_
#define INFINI_OPS_MOORE_MHC_PRE_NORM_CUH_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include "native/cuda/moore/quantization.cuh"

namespace infini::ops::mhc_detail {

__device__ __forceinline__ float WarpSum(float value) {
  for (int step = 16; step; step >>= 1)
    value += __shfl_xor_sync(0xffffffffu, value, step);
  return value;
}

// Keep Sinkhorn in warp registers; only the layer-input norm uses a block
// reduction. Preserve BF16 layer-input rounding before weighted RMSNorm.
template <int Splits, int Threads, bool Parallel = false, bool Pack = false,
          bool Cooperative = false>
__global__ void PreNorm(const float* mul, const float* squares,
                        const float* scale, const float* base,
                        const __mt_bfloat16* residual,
                        const __mt_bfloat16* weight, __mt_bfloat16* out,
                        float* post, float* comb, size_t tokens, size_t hidden,
                        float rms_eps, float hc_eps, int iters, float norm_eps,
                        uint8_t* packed = nullptr,
                        float* packed_scales = nullptr) {
  // The first few CTAs evaluate independent Sinkhorn rows. The remaining
  // CTAs compute normalized projections without waiting for those iterations.
  constexpr int rows_per_block = Cooperative ? 1 : 8;
  const int blocks =
      Parallel ? (tokens + rows_per_block - 1) / rows_per_block : 0;
  const bool sink = blockIdx.x < blocks;
  const int thread = threadIdx.x;
  const size_t t =
      sink ? blockIdx.x * rows_per_block + (Cooperative ? 0 : thread / 32)
           : blockIdx.x - blocks;
  if (sink && !Cooperative && (thread >= 32 * rows_per_block || t >= tokens))
    return;
  const int lane = thread % 32, warp = thread / 32;
  __shared__ float pre[4], sums[Threads / 32], inverse;
  extern __shared__ float values[];
  float mix = 0;
  __mt_bfloat16 src[4][4], weights[4];
  if constexpr (Cooperative) {
    // One block per token for each branch. Load one split per warp, then
    // accumulate all 32 splits in the original order in the first warp.
    static_assert(Parallel && Splits == 32 && Threads == 1024);
    __shared__ float part[32][24];
    float sq = squares[lane * tokens + t];
    float z = lane < 24 ? mul[(warp * tokens + t) * 24 + lane] : 0;
    if (!sink) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          src[k][j] = residual[(t * 4 + j) * 4096 + k * 1024 + thread];
        weights[k] =
            weight[Pack ? warp * 128 + k * 32 + lane : k * 1024 + thread];
      }
    }
    if (lane < 24) part[warp][lane] = z;
    __syncthreads();
    if (sink && warp) return;

    if (!warp) {
      float factor = rsqrtf(WarpSum(sq) / (4 * hidden) + rms_eps);
      if (lane < 24) {
#pragma unroll
        for (int k = 0; k < 32; k++) mix += part[k][lane];
        mix *= factor;
      }
    }
  } else if (sink || warp == 0) {
    const float square =
        WarpSum(lane < Splits ? squares[lane * tokens + t] : 0);
    const float factor = rsqrtf(square / (4 * hidden) + rms_eps);
    if (lane < 24) {
#pragma unroll
      for (int s = 0; s < Splits; ++s) mix += mul[(s * tokens + t) * 24 + lane];
      mix *= factor;
    }
  }
  if (!warp) {
    if (!sink && lane < 4)
      pre[lane] = 1.0f / (1.0f + expf(-(mix * scale[0] + base[lane]))) + hc_eps;
    if (!sink && lane >= 4 && lane < 8)
      post[t * 4 + lane - 4] =
          2.0f / (1.0f + expf(-(mix * scale[1] + base[lane])));
  }
  if (!sink) __syncthreads();
  if (Parallel ? sink : warp == 0) {
    float matrix = __shfl_sync(0xffffffffu, mix, (lane + 8) & 31);
    matrix = matrix * scale[2] + base[8 + (lane & 15)];
    float maximum = fmaxf(matrix, __shfl_xor_sync(0xffffffffu, matrix, 1));
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2));
    matrix = expf(matrix - maximum);
    float total = matrix + __shfl_xor_sync(0xffffffffu, matrix, 1);
    total += __shfl_xor_sync(0xffffffffu, total, 2);
    matrix = matrix / total + hc_eps;
    const int steps = Parallel ? 20 : iters;
#pragma unroll 4
    for (int iteration = 0; iteration < steps; ++iteration) {
      total = matrix + __shfl_xor_sync(0xffffffffu, matrix, 4);
      total += __shfl_xor_sync(0xffffffffu, total, 8);
      matrix /= total + hc_eps;
      if (iteration + 1 < steps) {
        total = matrix + __shfl_xor_sync(0xffffffffu, matrix, 1);
        total += __shfl_xor_sync(0xffffffffu, total, 2);
        matrix /= total + hc_eps;
      }
    }
    if (lane < 16) comb[t * 16 + lane] = matrix;
    if constexpr (Parallel) return;
  } else if constexpr (Cooperative) {
    float square = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float value = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) value += pre[j] * __bfloat162float(src[k][j]);
      value = __bfloat162float(__float2bfloat16_rn(value));
      values[k * 1024 + thread] = value;
      square += value * value;
    }
    square = WarpSum(square);
    if (!lane) sums[warp] = square;
  } else {
    // Overlap Sinkhorn with the residual projection. Keep the original
    // logical warp indices so the RMS reduction order stays unchanged.
    for (int w = Parallel ? warp : warp - 1; w < Threads / 32;
         w += Threads / 32 - (Parallel ? 0 : 1)) {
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
  if constexpr (Pack) {
    // 32 warps cover the 32 original scale groups. Preserve the BF16
    // normalization output for the compressor and reuse it in registers.
    static_assert(Threads == 1024 && Splits == 32 && Parallel);
    float v[4], maximum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int h = warp * 128 + j * 32 + lane;
      const auto y = __float2bfloat16_rn(
          values[h] * __bfloat162float(Cooperative ? weights[j] : weight[h]) *
          inverse);
      out[t * 4096 + h] = y;
      v[j] = __bfloat162float(y);
      maximum = fmaxf(maximum, fabsf(v[j]));
    }
    for (int d = 16; d; d >>= 1)
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, d));
    const float s = moore_quantization_detail::PowerOfTwoScale(
        fmaxf(maximum, 1e-4f) / 448.f);
    if (!lane) packed_scales[t * 32 + warp] = s;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float value = fminf(448.f, fmaxf(-448.f, v[j] / s));
      packed[t * 4096 + warp * 128 + j * 32 + lane] = __mt_fp8_e4m3(value).__x;
    }
    return;
  }
  if constexpr (Cooperative) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int h = thread + j * 1024;
      out[t * 4096 + h] = __float2bfloat16_rn(
          values[h] * __bfloat162float(weights[j]) * inverse);
    }
    return;
  }
  for (size_t h = thread; h < hidden; h += blockDim.x)
    out[t * hidden + h] =
        __float2bfloat16_rn(values[h] * __bfloat162float(weight[h]) * inverse);
}

}  // namespace infini::ops::mhc_detail

#endif
