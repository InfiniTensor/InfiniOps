// SPDX-License-Identifier: Apache-2.0
// Adapted from MooreThreads/vllm-musa 39e8534,
// csrc/musa/attention/deepseek_v4_inv_rope_fp8_quant.mu.
#ifndef INFINI_OPS_MOORE_ROTARY_EMBEDDING_QUANT_KERNEL_CUH_
#define INFINI_OPS_MOORE_ROTARY_EMBEDDING_QUANT_KERNEL_CUH_

#include "native/cuda/moore/quantization.cuh"

namespace infini::ops::moore_rotary_quant_detail {

template <size_t GroupSize, bool BlockScale = false>
__device__ float RotaryBlock(const __mt_bfloat16* row,
                             const float* coefficients, size_t rot_dim,
                             size_t rot_offset, size_t chunk, bool neox,
                             bool inverse, uint8_t* out) {
  const size_t lane = threadIdx.x % 32;
  float values[4], maximum = 0;
#pragma unroll
  for (size_t i = 0; i < GroupSize / 32; ++i) {
    const size_t column = chunk * GroupSize + lane + i * 32;
    float value = __bfloat162float(row[column]);
    if (column >= rot_offset && column < rot_offset + rot_dim) {
      const size_t local = column - rot_offset, half = rot_dim / 2;
      const bool second = neox ? local >= half : (local & 1);
      const size_t pair = neox ? local % half : local / 2;
      const size_t partner =
          neox ? (second ? local - half : local + half) : (local ^ 1);
      const float other = __bfloat162float(row[rot_offset + partner]);
      float sine = coefficients[half + pair];
      if (inverse) sine = -sine;
      value =
          value * coefficients[pair] + (second ? other * sine : -other * sine);
    }
    values[i] = value;
    maximum = fmaxf(maximum, fabsf(value));
  }
  for (int offset = 16; offset; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
  const float factor = moore_quantization_detail::PowerOfTwoScale(
      BlockScale ? fmaxf(maximum, 1e-4f) / 448.0f
                 : fmaxf(maximum / 448.0f, 1e-10f));
#pragma unroll
  for (size_t i = 0; i < GroupSize / 32; ++i) {
    const size_t column = chunk * GroupSize + lane + i * 32;
    const float quantized = fminf(448.0f, fmaxf(-448.0f, values[i] / factor));
    out[column] = __mt_fp8_e4m3(quantized).__x;
  }
  return factor;
}

// DeepSeek V4 TP8 has a single output group with eight 512-wide heads.
// The existing block conversion can use constant rotation and group offsets.
static __global__ void RotateDecode(const int64_t* positions,
                                    const __mt_bfloat16* input,
                                    const float* cache, uint8_t* out,
                                    float* scales) {
  const size_t head = blockIdx.x;
  const int chunk = threadIdx.x / 32;
  const float factor =
      RotaryBlock<128>(input + head * 512, cache + positions[head / 8] * 64, 64,
                       448, chunk, false, true, out + head * 512);
  if (!(threadIdx.x % 32)) scales[head * 4 + chunk] = factor;
}

template <size_t GroupSize>
__global__ void RotaryQuant(const int64_t* positions,
                            const __mt_bfloat16* input, const float* cache,
                            uint8_t* out, float* scale, size_t tokens,
                            size_t heads, size_t dim, size_t heads_per_group,
                            size_t rot_dim, size_t rot_offset, bool neox,
                            bool inverse) {
  const size_t token = blockIdx.x, head = blockIdx.y;
  const size_t chunk = static_cast<size_t>(blockIdx.z) * 4 + threadIdx.x / 32;
  if (chunk * GroupSize >= dim) return;
  const size_t lane = threadIdx.x % 32;
  const auto* row = input + (token * heads + head) * dim;
  const auto* coefficients = cache + positions[token] * rot_dim;
  const size_t group = heads == heads_per_group ? 0 : head / heads_per_group;
  const size_t local_head = head - group * heads_per_group;
  const size_t width = heads_per_group * dim;
  const auto factor = RotaryBlock<GroupSize>(
      row, coefficients, rot_dim, rot_offset, chunk, neox, inverse,
      out + (group * tokens + token) * width + local_head * dim);
  if (!lane)
    scale[(group * tokens + token) * (width / GroupSize) +
          local_head * (dim / GroupSize) + chunk] = factor;
}

}  // namespace infini::ops::moore_rotary_quant_detail

#endif
