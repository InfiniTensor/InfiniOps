#ifndef INFINI_OPS_MOORE_BLOCK_QUANT_GROUP_CUH_
#define INFINI_OPS_MOORE_BLOCK_QUANT_GROUP_CUH_

#include "native/cuda/moore/quantization.cuh"

namespace infini::ops::moore_block_quant_detail {
template <typename T, int GroupSize>
__device__ __forceinline__ void QuantizeGroup(const T* input, uint8_t* out,
                                              float* scales, size_t groups,
                                              size_t block) {
  const size_t group = block * (blockDim.x / 32) + threadIdx.x / 32;
  if (group >= groups) return;
  const int lane = threadIdx.x % 32;
  float values[GroupSize / 32];
  float maximum = 0;
#pragma unroll
  for (int i = 0; i < GroupSize / 32; ++i) {
    values[i] = Caster<Device::Type::kMoore>::Cast<float>(
        input[group * GroupSize + lane + i * 32]);
    maximum = fmaxf(maximum, fabsf(values[i]));
  }
  for (int offset = 16; offset; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
  const float scale = moore_quantization_detail::PowerOfTwoScale(
      fmaxf(maximum, 1e-4f) / 448.0f);
  if (!lane) scales[group] = scale;
#pragma unroll
  for (int i = 0; i < GroupSize / 32; ++i) {
    const float value = fminf(448.0f, fmaxf(-448.0f, values[i] / scale));
    out[group * GroupSize + lane + i * 32] = __mt_fp8_e4m3(value).__x;
  }
}
}  // namespace infini::ops::moore_block_quant_detail
#endif
