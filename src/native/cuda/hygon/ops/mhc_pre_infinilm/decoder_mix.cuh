#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace infini::ops::v4_mhc_opt {
static __device__ __forceinline__ float ordered_splits(const float* values,
                                                       size_t stride) {
  float partials[4] = {};
  for (unsigned split = 0; split < 32; split += 4)
    for (unsigned group = 0; group < 4; ++group)
      partials[group] += values[(split + group) * stride];
  return ((partials[0] + partials[1]) + partials[2]) + partials[3];
}
static __device__ __forceinline__ float ordered_pairs(float a, float b, float c,
                                                      float d) {
  return (a + b) + (c + d);
}
static __device__ __forceinline__ float wave_value(float value,
                                                   unsigned source) {
  return __shfl(value, source, 64);
}
template <bool Split>
static __device__ __forceinline__ float logistic(float value) {
  return 1.0f /
         (1.0f + (Split ? __builtin_amdgcn_exp2f(-value * 1.4426950408889634f)
                        : expf(-value)));
}

// Use scalar round-to-nearest-even for each packed BF16 result.
static __device__ __forceinline__ unsigned prefill_bf16_bits(float value) {
  const unsigned bits = __float_as_uint(value);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return unsigned(__bfloat16_as_ushort(__float2bfloat16(value)));
  }
  return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

// Lanes 0..3 produce pre, 4..7 post, and 8..23 the 4x4 matrix. Every matrix
// element follows the scalar reference's exact FP32 operation/reduction order.
template <bool Split, bool Vectorized = false, unsigned SplitParts = 32>
static __global__ void mix_parallel(const __nv_bfloat16* residual,
                                    const float* values, const float* scales,
                                    const float* bias, __nv_bfloat16* collapsed,
                                    float* post, float* combination,
                                    size_t rows, size_t hidden, float eps,
                                    int64_t iterations, const float* squares,
                                    float norm_eps,
                                    bool wide_prefill_reference = false) {
  __shared__ float pre[4];
  const unsigned tid = threadIdx.x;
  for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    float value = 0.0f;
    if (tid < 24) {
      if constexpr (Split) {
        const auto accumulate = [](const float* x, size_t stride) {
          if constexpr (SplitParts == 2)
            return x[0] + x[stride];
          else
            return ordered_splits(x, stride);
        };
        const float inverse = rsqrtf(
            accumulate(squares + row, rows) / float(4 * hidden) + norm_eps);
        value = accumulate(values + row * 24 + tid, rows * 24) * inverse;
      } else
        value = values[row * 24 + tid];
    }
    if (tid < 4)
      pre[tid] = logistic<Split>(value * scales[0] + bias[tid]) + eps;
    if (tid >= 4 && tid < 8)
      post[row * 4 + tid - 4] =
          2 * logistic<Split>(value * scales[1] + bias[tid]);
    if (tid >= 8 && tid < 24) {
      const unsigned i = (tid - 8) / 4, j = (tid - 8) % 4, base = 8 + i * 4;
      float matrix = value * scales[2] + bias[tid];
      const float m0 = wave_value(matrix, base),
                  m1 = wave_value(matrix, base + 1);
      const float m2 = wave_value(matrix, base + 2),
                  m3 = wave_value(matrix, base + 3);
      float maximum = -INFINITY;
      maximum = fmaxf(maximum, m0);
      maximum = fmaxf(maximum, m1);
      maximum = fmaxf(maximum, m2);
      maximum = fmaxf(maximum, m3);
      matrix = expf(matrix - maximum);
      const float e0 = wave_value(matrix, base),
                  e1 = wave_value(matrix, base + 1);
      const float e2 = wave_value(matrix, base + 2),
                  e3 = wave_value(matrix, base + 3);
      float total;
      if constexpr (Split)
        total = ordered_pairs(e0, e1, e2, e3);
      else {
        total = 0.0f;
        total += e0;
        total += e1;
        total += e2;
        total += e3;
      }
      matrix = matrix / total + eps;
      for (int64_t iteration = 0; iteration < iterations; ++iteration) {
        if (iteration) {
          const float a = wave_value(matrix, base),
                      b = wave_value(matrix, base + 1);
          const float c = wave_value(matrix, base + 2),
                      d = wave_value(matrix, base + 3);
          if constexpr (Split)
            total = ordered_pairs(a, b, c, d) + eps;
          else {
            total = eps;
            total += a;
            total += b;
            total += c;
            total += d;
          }
          matrix /= total;
        }
        const float a = wave_value(matrix, 8 + j),
                    b = wave_value(matrix, 12 + j);
        const float c = wave_value(matrix, 16 + j),
                    d = wave_value(matrix, 20 + j);
        if constexpr (Split) {
          const float even = ordered_pairs(a, d, c, b) + eps;
          const float odd = ordered_pairs(b, a, d, c) + eps;
          matrix /= (i % 2 ? odd : even);
        } else {
          total = eps;
          total += a;
          total += b;
          total += c;
          total += d;
          matrix /= total;
        }
      }
      combination[row * 16 + tid - 8] = matrix;
    }
    __syncthreads();
    if constexpr (Vectorized) {
      for (size_t col = size_t(tid) * 2; col < hidden; col += blockDim.x * 2) {
        if constexpr (Split) {
          using Pair = float __attribute__((ext_vector_type(2)));
          const auto load = [&](unsigned h) {
            const auto* here = residual + (row * 4 + h) * hidden + col;
            const auto bits = *reinterpret_cast<const unsigned*>(here);
            return Pair{__uint_as_float(bits << 16),
                        __uint_as_float(bits & 0xffff0000u)};
          };
          const auto weighted = [&](Pair a, float scale, Pair b) {
#if defined(__gfx936__)
            Pair value;
            const Pair factors{scale, scale};
            asm("v_pk_fma_f32 %0, %1, %2, %3"
                : "=v"(value)
                : "v"(a), "v"(factors), "v"(b));
            return value;
#else
            return Pair{fmaf(a[0], scale, b[0]), fmaf(a[1], scale, b[1])};
#endif
          };
          const auto result = weighted(load(0), pre[0], load(1) * pre[1]) +
                              weighted(load(2), pre[2], load(3) * pre[3]);
          const auto lo =
              unsigned(__bfloat16_as_ushort(__float2bfloat16_rz(result[0])));
          const auto hi =
              unsigned(__bfloat16_as_ushort(__float2bfloat16_rz(result[1])));
          *reinterpret_cast<unsigned*>(collapsed + row * hidden + col) =
              lo | (hi << 16);
        } else {
          float lo = 0.0f, hi = 0.0f;
#pragma unroll
          for (unsigned h = 0; h < 4; ++h) {
            const auto* here = residual + (row * 4 + h) * hidden + col;
            const auto pair = *reinterpret_cast<const unsigned*>(here);
            lo += __uint_as_float(pair << 16) * pre[h];
            hi += __uint_as_float(pair & 0xffff0000u) * pre[h];
          }
          const auto l = prefill_bf16_bits(lo);
          const auto h = prefill_bf16_bits(hi);
          *reinterpret_cast<unsigned*>(collapsed + row * hidden + col) =
              l | (h << 16);
        }
      }
    } else
      for (size_t col = tid; col < hidden; col += blockDim.x) {
        if constexpr (Split) {
          const float a = __bfloat162float(residual[row * 4 * hidden + col]);
          const float b =
              __bfloat162float(residual[(row * 4 + 1) * hidden + col]);
          const float c =
              __bfloat162float(residual[(row * 4 + 2) * hidden + col]);
          const float d =
              __bfloat162float(residual[(row * 4 + 3) * hidden + col]);
          if (wide_prefill_reference && rows > 128 && hidden == 4096) {
            const float pair = (col & 1) ? fmaf(a, pre[0], b * pre[1])
                                         : fmaf(b, pre[1], a * pre[0]);
            const float result = fmaf(d, pre[3], fmaf(c, pre[2], pair));
            collapsed[row * hidden + col] = __float2bfloat16_rz(result);
            continue;
          }
          const float left = fmaf(a, pre[0], b * pre[1]);
          const float right = fmaf(c, pre[2], d * pre[3]);
          collapsed[row * hidden + col] = __float2bfloat16_rz(left + right);
        } else {
          float sum = 0.0f;
          for (unsigned stream = 0; stream < 4; ++stream)
            sum +=
                __bfloat162float(residual[(row * 4 + stream) * hidden + col]) *
                pre[stream];
          collapsed[row * hidden + col] = __float2bfloat16(sum);
        }
      }
    __syncthreads();
  }
}
}  // namespace infini::ops::v4_mhc_opt
