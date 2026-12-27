#pragma once
#include "gemv_decode.cuh"
namespace infini::ops::hygon_i8_gemm {
template <class T, bool Dpp>
__global__ void GemvVector2048(T* out, const int8_t* x, const int8_t* w,
                               const float* xs, const float* ws, const T* bias,
                               int n, ptrdiff_t bias_col) {
  const int lane = threadIdx.x & 63;
  const int col = blockIdx.x * 4 + threadIdx.x / 64;
  if (col >= n) return;
  const int4* a = reinterpret_cast<const int4*>(x);
  const int4* b =
      reinterpret_cast<const int4*>(w + static_cast<size_t>(col) * 2048);
  int sum = 0;
#pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int4 av = __ldg(a + lane + step * 64),
               bv = __ldg(b + lane + step * 64);
    sum = __builtin_amdgcn_sdot4(av.x, bv.x, sum, false);
    sum = __builtin_amdgcn_sdot4(av.y, bv.y, sum, false);
    sum = __builtin_amdgcn_sdot4(av.z, bv.z, sum, false);
    sum = __builtin_amdgcn_sdot4(av.w, bv.w, sum, false);
  }
  if constexpr (Dpp) {
    sum += __builtin_amdgcn_mov_dpp(sum, 0xb1, 0xf, 0xf, false);
    sum += __builtin_amdgcn_mov_dpp(sum, 0x4e, 0xf, 0xf, false);
    sum += __builtin_amdgcn_mov_dpp(sum, 0x141, 0xf, 0xf, false);
    sum += __builtin_amdgcn_mov_dpp(sum, 0x140, 0xf, 0xf, false);
    sum += __builtin_amdgcn_mov_dpp(sum, 0x142, 0xa, 0xf, false);
    sum += __builtin_amdgcn_mov_dpp(sum, 0x143, 0xc, 0xf, false);
    sum = __builtin_amdgcn_readlane(sum, 63);
  } else {
#pragma unroll
    for (int offset = 32; offset; offset /= 2)
      sum += __shfl_down_sync(0xffffffffffffffffull, sum, offset, 64);
  }
  if (lane == 0) {
    float scale = __fmul_rn(xs[0], ws[col]);
    asm volatile("" : "+v"(scale));
    float value = __fmul_rn(static_cast<float>(sum), scale);
    if (bias)
      value +=
          infini::ops::Caster<infini::ops::Device::Type::kHygon>::template Cast<
              float>(bias[col * bias_col]);
    asm volatile("" : "+v"(value));
    out[col] = RoundOutput<T>(value);
  }
}

}  // namespace infini::ops::hygon_i8_gemm
