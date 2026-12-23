#pragma once
#include "gemv_decode.cuh"
namespace infini::ops::hygon_i8_gemm {
template <class T>
__global__ void GemvPackedDpp(T* out, const int8_t* x, const int8_t* w,
                              const float* xs, const float* ws, const T* bias,
                              int n, ptrdiff_t bias_col) {
  const int lane = threadIdx.x % 64, col = blockIdx.x * 4 + threadIdx.x / 64;
  if (col >= n) return;
  const int32_t* a = reinterpret_cast<const int32_t*>(x);
  const int32_t* b = reinterpret_cast<const int32_t*>(w + col * 512);
  int sum = 0;
#pragma unroll
  for (int i = lane; i < 128; i += 64)
    sum = __builtin_amdgcn_sdot4(__ldg(a + i), __ldg(b + i), sum, false);
#if defined(__gfx936__)
  sum += __builtin_amdgcn_mov_dpp(sum, 0xb1, 0xf, 0xf, false);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x4e, 0xf, 0xf, false);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x141, 0xf, 0xf, false);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x140, 0xf, 0xf, false);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x142, 0xa, 0xf, false);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x143, 0xc, 0xf, false);
  sum = __builtin_amdgcn_readlane(sum, 63);
#else
#pragma unroll
  for (int off = 32; off; off /= 2)
    sum += __shfl_down_sync(0xffffffffffffffffull, sum, off, 64);
#endif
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
