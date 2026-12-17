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
  const size_t row = static_cast<size_t>(blockIdx.x) * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const size_t group = blockIdx.y;
  if (row >= rows || (total && row >= *total)) return;
  if (sorted && sorted[row] >= num_routes) {
    for (int i = 0; i < 4; ++i)
      out[row * hidden + group * 128 + lane + i * 32] = 0;
    if (!lane) scales[row * (hidden / 128) + group] = 1.0f;
    return;
  }
  // Dense shared rows follow the routed rows without a routing weight.
  const bool shared = !sorted && row >= num_routes;
  const float weight = shared ? 1.f : weights[row];
  float values[4];
  float maximum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const size_t col = group * 128 + lane + i * 32;
    float gate = static_cast<float>(input[row * 2 * hidden + col]);
    float up = static_cast<float>(input[row * 2 * hidden + hidden + col]);
    if (gate > limit) gate = limit;
    if (up < -limit) up = -limit;
    if (up > limit) up = limit;
    const float activated = shared
                                ? gate / (1.0f + expf(-gate))
                                : silu_detail::Silu<Device::Type::kMoore>(gate);
    const auto rounded = Caster<Device::Type::kMoore>::Cast<__mt_bfloat16>(
        __fmul_rn(__fmul_rn(activated, up), weight));
    values[i] = static_cast<float>(rounded);
    maximum = fmaxf(maximum, fabsf(values[i]));
  }
  for (int offset = 16; offset; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
  const float scale = moore_quantization_detail::PowerOfTwoScale(
      fmaxf(maximum, 1e-4f) / 448.0f);
  if (!lane) scales[row * (hidden / 128) + group] = scale;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const size_t col = group * 128 + lane + i * 32;
    const float value = fminf(448.0f, fmaxf(-448.0f, values[i] / scale));
    out[row * hidden + col] = __mt_fp8_e4m3(value).__x;
  }
}

}  // namespace infini::ops::moore_moe_silu_and_mul_quant_detail
