#include "kernel.cuh"

namespace infini::ops {

namespace moore_mhc_post_detail {
__global__ void PostPacked(const __mt_bfloat16* input,
                           const __mt_bfloat16* residual, const float* post,
                           const float* comb, __mt_bfloat16* out,
                           size_t hidden) {
  const size_t t = blockIdx.x;
  const size_t h = (blockIdx.y * blockDim.x + threadIdx.x) * 2;
  if (h >= hidden) return;
  const auto packed_x =
      *reinterpret_cast<const uint32_t*>(input + t * hidden + h);
  const auto* x = reinterpret_cast<const __mt_bfloat16*>(&packed_x);
  float r[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto packed =
        *reinterpret_cast<const uint32_t*>(residual + (t * 4 + i) * hidden + h);
    const auto* values = reinterpret_cast<const __mt_bfloat16*>(&packed);
    r[i][0] = __bfloat162float(values[0]);
    r[i][1] = __bfloat162float(values[1]);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float first = post[t * 4 + j] * __bfloat162float(x[0]);
    float second = post[t * 4 + j] * __bfloat162float(x[1]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float coefficient = comb[t * 16 + i * 4 + j];
      first += coefficient * r[i][0];
      second += coefficient * r[i][1];
    }
    alignas(4) const __mt_bfloat16 values[2]{__float2bfloat16_rn(first),
                                             __float2bfloat16_rn(second)};
    *reinterpret_cast<uint32_t*>(out + (t * 4 + j) * hidden + h) =
        *reinterpret_cast<const uint32_t*>(values);
  }
}

__global__ void Post(const __mt_bfloat16* input, const __mt_bfloat16* residual,
                     const float* post, const float* comb, __mt_bfloat16* out,
                     size_t hidden) {
  const size_t t = blockIdx.x;
  const size_t h = blockIdx.y * blockDim.x + threadIdx.x;
  if (h >= hidden) return;
  const float x = __bfloat162float(input[t * hidden + h]);
  float r[4];
  for (int i = 0; i < 4; ++i)
    r[i] = __bfloat162float(residual[(t * 4 + i) * hidden + h]);
  for (int j = 0; j < 4; ++j) {
    float value = post[t * 4 + j] * x;
    for (int i = 0; i < 4; ++i) value += comb[t * 16 + i * 4 + j] * r[i];
    out[(t * 4 + j) * hidden + h] = __float2bfloat16_rn(value);
  }
}
}  // namespace moore_mhc_post_detail

}  // namespace infini::ops
