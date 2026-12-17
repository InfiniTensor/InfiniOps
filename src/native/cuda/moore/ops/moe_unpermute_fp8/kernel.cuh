#ifndef INFINI_OPS_MOORE_MOE_UNPERMUTE_FP8_KERNEL_CUH_
#define INFINI_OPS_MOORE_MOE_UNPERMUTE_FP8_KERNEL_CUH_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>
#include <type_traits>

namespace infini::ops {

namespace moore_moe_unpermute_fp8_detail {
template <int Vec, typename T, int K = 0>
__global__ void Unpermute(const __mt_bfloat16* __restrict__ input,
                          const int32_t* __restrict__ inverse,
                          const __mt_bfloat16* residual, size_t topk,
                          size_t width, T* output) {
  const size_t token = blockIdx.x;
  const size_t col = (blockIdx.y * blockDim.x + threadIdx.x) * Vec;
  if (col < width) {
    float sum[Vec] = {};
    const size_t routes = K ? K : topk;
    // Direct projections already return route slots in token order. Load those
    // rows in parallel with the inverse map, then check for a remapped token.
    if constexpr (K && Vec == 1) {
      // The host checks that every dense input offset fits in 32 bits.
      const uint32_t stride = static_cast<uint32_t>(width);
      const uint32_t column = static_cast<uint32_t>(col);
      bool direct = true;
      float value = 0;
#pragma unroll
      for (int j = 0; j < K; ++j) {
        const uint32_t slot = token * K + j;
        direct &= static_cast<uint32_t>(inverse[slot]) == slot;
        value += static_cast<float>(input[slot * stride + column]);
      }
      if (direct) {
        if (residual)
          value += static_cast<float>(residual[token * width + col]);
        output[token * width + col] = static_cast<T>(value);
        return;
      }
    }
    for (size_t j = 0; j < routes; ++j) {
      const int32_t row = inverse[token * routes + j];
      if (row >= 0) {
        if constexpr (Vec == 4) {
          const auto value =
              *reinterpret_cast<const uint2*>(input + row * width + col);
          const auto* elements = reinterpret_cast<const __mt_bfloat16*>(&value);
#pragma unroll
          for (int i = 0; i < Vec; ++i)
            sum[i] += static_cast<float>(elements[i]);
        } else {
          sum[0] += static_cast<float>(input[row * width + col]);
        }
      }
    }
    if (residual) {
#pragma unroll
      for (int i = 0; i < Vec; ++i)
        sum[i] += static_cast<float>(residual[token * width + col + i]);
    }
    if constexpr (Vec == 4 && std::is_same_v<T, float>) {
      *reinterpret_cast<float4*>(output + token * width + col) =
          make_float4(sum[0], sum[1], sum[2], sum[3]);
    } else if constexpr (Vec == 4) {
      alignas(8) __mt_bfloat16 values[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) values[i] = __float2bfloat16_rn(sum[i]);
      *reinterpret_cast<uint2*>(output + token * width + col) =
          *reinterpret_cast<const uint2*>(values);
    } else {
      output[token * width + col] = static_cast<T>(sum[0]);
    }
  }
}
}  // namespace moore_moe_unpermute_fp8_detail

}  // namespace infini::ops

#endif
