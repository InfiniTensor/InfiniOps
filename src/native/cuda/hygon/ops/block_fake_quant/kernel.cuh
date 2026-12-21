#pragma once
#include "native/cuda/hygon/ops/pack_fp4_rows/kernel.cuh"

namespace infini::ops::block_fake_quant {
// Work in the original exponent range. In particular, do not reinterpret
// E4M3FN as the FNUZ format used on some HCUs.
__device__ inline float RoundFp8(float x, float peak) {
  const float s = fmaxf(peak, 1.e-4f) / 448.f;
  unsigned u = __float_as_uint(s);
  int scale_exp = int(u >> 23) + ((u & 0x7fffff) != 0);
  int exponent = int(__float_as_uint(fabsf(x)) >> 23);
  float step =
      __uint_as_float(unsigned(max(exponent, scale_exp - 6) - 3) << 23);
  return nearbyintf(x / step) * step;
}

template <int Bits>
__global__ void RoundBlocks(const __nv_bfloat16* x, __nv_bfloat16* out,
                            int64_t count) {
  using Cast = Caster<Device::Type::kHygon>;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(gridDim.x) * blockDim.x) {
    float v = Cast::Cast<float>(x[i]);
    float peak = fabsf(v);
#pragma unroll
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    if constexpr (Bits == 8) {
      v = RoundFp8(v, peak);
    } else {
      unsigned s = fp4_rows::EncodeScale<32>(peak);
      v = fp4_rows::Decode<32>(fp4_rows::Encode(v, fp4_rows::Scale<32>(s)), s);
    }
    out[i] = Cast::Cast<__nv_bfloat16>(v);
  }
}
}  // namespace infini::ops::block_fake_quant
