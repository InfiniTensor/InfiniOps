#include "kernel.cuh"

// clang-format off
#include "native/cuda/moore/polyfills.cuh"
// clang-format on

#include "native/cuda/moore/quantization.cuh"
#include "native/cuda/ops/silu/kernel.cuh"

namespace infini::ops::moore_moe_silu_and_mul_quant_detail {

__global__ void Quantize(const __mt_bfloat16* input, const float* weights,
                         const int32_t* sorted, const int32_t* total,
                         int64_t num_routes, size_t rows, size_t hidden,
                         float limit, uint8_t* out, float* scales) {
  const size_t row = static_cast<size_t>(blockIdx.x) * 16 + threadIdx.x / 16;
  const int lane = threadIdx.x % 16;
  if (row >= rows || row >= *total) return;
  if (sorted[row] >= num_routes) {
    for (size_t col = lane; col < hidden; col += 16)
      out[row * hidden + col] = 0;
    for (size_t group = lane; group < hidden / 128; group += 16)
      scales[row * (hidden / 128) + group] = 1.0f;
    return;
  }
  const unsigned mask = threadIdx.x % 32 < 16 ? 0x0000ffff : 0xffff0000;
  const float weight = weights[row];
  for (size_t group = 0; group < hidden / 128; ++group) {
    float values[8];
    float maximum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const size_t col = group * 128 + lane + i * 16;
      float gate = static_cast<float>(input[row * 2 * hidden + col]);
      float up = static_cast<float>(input[row * 2 * hidden + hidden + col]);
      if (gate > limit) gate = limit;
      if (up < -limit) up = -limit;
      if (up > limit) up = limit;
      const float activated = silu_detail::Silu<Device::Type::kMoore>(gate);
      const auto rounded = Caster<Device::Type::kMoore>::Cast<__mt_bfloat16>(
          __fmul_rn(__fmul_rn(activated, up), weight));
      values[i] = static_cast<float>(rounded);
      maximum = fmaxf(maximum, fabsf(values[i]));
    }
    for (int offset = 8; offset; offset /= 2)
      maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, offset));
    const float scale = moore_quantization_detail::PowerOfTwoScale(
        fmaxf(maximum, 1e-4f) / 448.0f);
    if (!lane) scales[row * (hidden / 128) + group] = scale;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const size_t col = group * 128 + lane + i * 16;
      const float value = fminf(448.0f, fmaxf(-448.0f, values[i] / scale));
      out[row * hidden + col] = __mt_fp8_e4m3(value).__x;
    }
  }
}

}  // namespace infini::ops::moore_moe_silu_and_mul_quant_detail
