#include "kernel.cuh"

// clang-format off
#include "native/cuda/moore/polyfills.cuh"
// clang-format on

#include "native/cuda/moore/quantization.cuh"
#include "native/cuda/ops/silu/kernel.cuh"

namespace infini::ops::moore_moe_silu_and_mul_quant_detail {

__device__ __forceinline__ __mt_bfloat16 Activate(float gate, float up,
                                                  float limit, float weight,
                                                  bool shared) {
  if (gate > limit) gate = limit;
  if (up < -limit) up = -limit;
  if (up > limit) up = limit;
  const float activated = shared
                              ? gate / (1.0f + expf(-gate))
                              : silu_detail::Silu<Device::Type::kMoore>(gate);
  const auto rounded = Caster<Device::Type::kMoore>::Cast<__mt_bfloat16>(
      __fmul_rn(__fmul_rn(activated, up), weight));
  return rounded;
}

// Dense expert workspace has one contiguous, aligned gate/up pair per row.
// Keep the BF16 rounding and the original two 128-value scale groups.
struct alignas(8) Four {
  __mt_bfloat16 x[4];
};
// Each half block computes the same ordered sum as one original gate tile.
// Only the staging of the rounded BF16 values changes.
__global__ void FinishGateActivated(const float* products, const float* as,
                                    const float* ws, const float* shared_ws,
                                    const int32_t* ids, const float* weights,
                                    float limit, uint8_t* bytes,
                                    float* scales) {
  const int row = blockIdx.x / 2, c = blockIdx.x % 2 + (threadIdx.x / 128) * 2;
  const int token = row < 24 ? row / 6 : row - 24;
  const float* scale = row < 24 ? ws + ids[row] * 128 : shared_ws;
  float sum = 0;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const float dot =
        products[(row * 32 + k) * 512 + c * 128 + threadIdx.x % 128];
    const float factor = as[token * 32 + k] * scale[c * 32 + k];
    sum += dot * factor;
  }

  __shared__ __align__(8) __mt_bfloat16 tile[256];
  tile[threadIdx.x] = __float2bfloat16(sum);
  __syncthreads();
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  const bool shared = row >= 24;
  const float weight = shared ? 1.f : weights[row];
  const Four* pair = reinterpret_cast<const Four*>(tile) + lane;
  const Four a = pair[0], b = pair[32];
  float values[4], maximum = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    values[i] = __bfloat162float(Activate(__bfloat162float(a.x[i]),
                                          __bfloat162float(b.x[i]), limit,
                                          weight, shared));
    maximum = fmaxf(maximum, fabsf(values[i]));
  }
  for (int d = 16; d; d /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, d));
  const float s =
      moore_quantization_detail::PowerOfTwoScale(fmaxf(maximum, 1e-4f) / 448.f);
  if (!lane) scales[blockIdx.x] = s;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    values[i] = fminf(448.f, fmaxf(-448.f, values[i] / s));
  reinterpret_cast<uint32_t*>(bytes)[blockIdx.x * 32 + lane] =
      __mt_fp8x4_e4m3(make_float4(values[0], values[1], values[2], values[3]))
          .__x;
}

__global__ void QuantizeDense256(const __mt_bfloat16* input,
                                 const float* weights, int num_routes, int rows,
                                 float limit, uint8_t* out, float* scales) {
  const int group = blockIdx.x * 8 + threadIdx.x / 32;
  const int row = group / 2;
  if (row >= rows) return;
  const int lane = threadIdx.x % 32;
  const int index = group * 32 + lane;
  const bool shared = row >= num_routes;
  const float weight = shared ? 1.f : weights[row];
  const Four* pair = reinterpret_cast<const Four*>(input) + index + row * 64;
  const Four a = pair[0], b = pair[64];
  float values[4], maximum = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    values[i] = __bfloat162float(Activate(__bfloat162float(a.x[i]),
                                          __bfloat162float(b.x[i]), limit,
                                          weight, shared));
    maximum = fmaxf(maximum, fabsf(values[i]));
  }
  for (int d = 16; d; d /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, d));
  const float scale = moore_quantization_detail::PowerOfTwoScale(
      fmaxf(maximum, 1e-4f) / 448.0f);
  if (!lane) scales[group] = scale;
#pragma unroll
  for (int i = 0; i < 4; i++)
    values[i] = fminf(448.f, fmaxf(-448.f, values[i] / scale));
  reinterpret_cast<uint32_t*>(out)[index] =
      __mt_fp8x4_e4m3(make_float4(values[0], values[1], values[2], values[3]))
          .__x;
}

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
    const auto rounded = Activate(gate, up, limit, weight, shared);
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
