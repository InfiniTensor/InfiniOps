// SPDX-License-Identifier: Apache-2.0
// Adapted from MooreThreads/vllm-musa 39e8534,
// csrc/musa/attention/deepseek_v4_inv_rope_fp8_quant.mu.
#ifndef INFINI_OPS_MOORE_ROTARY_EMBEDDING_QUANT_KERNEL_H_
#define INFINI_OPS_MOORE_ROTARY_EMBEDDING_QUANT_KERNEL_H_

#include "base/rotary_embedding_quant.h"
#include "native/cuda/moore/quantization.cuh"

namespace infini::ops {
namespace moore_rotary_quant_detail {
template <size_t GroupSize>
__global__ void RotaryQuant(const int64_t* positions,
                            const __mt_bfloat16* input, const float* cache,
                            uint8_t* out, float* scale, size_t tokens,
                            size_t heads, size_t dim, size_t heads_per_group,
                            size_t rot_dim, size_t rot_offset, bool neox,
                            bool inverse) {
  const size_t row_index =
      static_cast<size_t>(blockIdx.x) * 4 + threadIdx.x / 32;
  if (row_index >= tokens * heads) return;
  const size_t head = row_index % heads, token = row_index / heads;
  const size_t lane = threadIdx.x % 32;
  const auto* row = input + (token * heads + head) * dim;
  const auto* coefficients = cache + positions[token] * rot_dim;
  const size_t group = head / heads_per_group,
               local_head = head % heads_per_group;
  const size_t width = heads_per_group * dim;
  for (size_t chunk = 0; chunk < dim / GroupSize; ++chunk) {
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
        value = value * coefficients[pair] +
                (second ? other * sine : -other * sine);
      }
      values[i] = value;
      maximum = fmaxf(maximum, fabsf(value));
    }
    for (int offset = 16; offset; offset /= 2)
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
    const float factor = moore_quantization_detail::PowerOfTwoScale(
        fmaxf(maximum / 448.0f, 1e-10f));
    if (!lane)
      scale[(group * tokens + token) * (width / GroupSize) +
            local_head * (dim / GroupSize) + chunk] = factor;
#pragma unroll
    for (size_t i = 0; i < GroupSize / 32; ++i) {
      const size_t column = chunk * GroupSize + lane + i * 32;
      const float quantized = fminf(448.0f, fmaxf(-448.0f, values[i] / factor));
      out[(group * tokens + token) * width + local_head * dim + column] =
          __mt_fp8_e4m3(quantized).__x;
    }
  }
}
}  // namespace moore_rotary_quant_detail

template <>
class Operator<RotaryEmbeddingQuant, Device::Type::kMoore>
    : public RotaryEmbeddingQuant {
 public:
  bool capture_safe() const override { return true; }
  using RotaryEmbeddingQuant::RotaryEmbeddingQuant;
  void operator()(const Tensor positions, const Tensor input,
                  const Tensor cos_sin_cache, const int64_t rope_dim_offset,
                  const bool is_neox, const bool inverse,
                  const int64_t group_size, Tensor out,
                  Tensor scale) const override {
    if (!input.size(0)) return;
    const auto tokens = input.size(0), heads = input.size(1),
               dim = input.size(2);
    DispatchFunc<List<64, 128>>(
        group_size,
        [&](auto tag) {
          moore_rotary_quant_detail::RotaryQuant<decltype(tag)::value>
              <<<(tokens * heads + 3) / 4, 128, 0,
                 static_cast<musaStream_t>(stream_)>>>(
                  static_cast<const int64_t*>(positions.data()),
                  static_cast<const __mt_bfloat16*>(input.data()),
                  static_cast<const float*>(cos_sin_cache.data()),
                  static_cast<uint8_t*>(out.data()),
                  static_cast<float*>(scale.data()), tokens, heads, dim,
                  heads / out.size(0), cos_sin_cache.size(1), rope_dim_offset,
                  is_neox, inverse);
        },
        "Moore RotaryEmbeddingQuant");
    assert(musaGetLastError() == musaSuccess);
  }
};
}  // namespace infini::ops
#endif
