#pragma once
#include "native/cuda/hygon/ops/i8_gemm/gemv_decode.cuh"
#include "native/cuda/hygon/ops/per_channel_quant_i8/quant_scale.cuh"
namespace infini::ops::hygon_dynamic_linear {
template <class T>
__global__ void FusedSingleRow(const T* x, const int8_t* w, const float* ws,
                               T* y, int n) {
  const int lane = threadIdx.x % 64, col = blockIdx.x * 4 + threadIdx.x / 64;
  if (col >= n) return;
  float v[8];
  float maximum = 0.f;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    auto p = *reinterpret_cast<const hygon_dynamic_int8::QuantPack4<T>*>(
        x + lane * 4 + i * 256);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      v[i * 4 + j] = Caster<Device::Type::kHygon>::template Cast<float>(p.v[j]);
      maximum = fmaxf(maximum, fabsf(v[i * 4 + j]));
    }
  }
  uint32_t a = __float_as_uint(maximum), b;
#define MAX_DPP(ctrl, mask)                                \
  b = __builtin_amdgcn_mov_dpp(a, ctrl, mask, 0xf, false); \
  a = a > b ? a : b
  MAX_DPP(0xb1, 0xf);
  MAX_DPP(0x4e, 0xf);
  MAX_DPP(0x141, 0xf);
  MAX_DPP(0x140, 0xf);
  MAX_DPP(0x142, 0xa);
  MAX_DPP(0x143, 0xc);
#undef MAX_DPP
  float absmax =
      fmaxf(__uint_as_float(__builtin_amdgcn_readlane(a, 63)), 1.e-10f);
  float scale = hygon_dynamic_int8::Divide127(absmax), inverse = 127.f / absmax;
  int sum = 0;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    uint32_t packed = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int q = __float2int_rn(v[i * 4 + j] * inverse);
      packed |=
          static_cast<uint32_t>(static_cast<uint8_t>(min(max(q, -127), 127)))
          << (8 * j);
    }
    int32_t weight =
        __ldg(reinterpret_cast<const int32_t*>(w + col * 512) + lane + i * 64);
    sum = __builtin_amdgcn_sdot4(static_cast<int32_t>(packed), weight, sum,
                                 false);
  }
  sum += __builtin_amdgcn_mov_dpp(sum, 0xb1, 0xf, 0xf, false);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x4e, 0xf, 0xf, false);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x141, 0xf, 0xf, false);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x140, 0xf, 0xf, false);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x142, 0xa, 0xf, false);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x143, 0xc, 0xf, false);
  sum = __builtin_amdgcn_readlane(sum, 63);
  if (lane == 0) {
    float joint = __fmul_rn(scale, ws[col]);
    asm volatile("" : "+v"(joint));
    float value = __fmul_rn(float(sum), joint);
    asm volatile("" : "+v"(value));
    y[col] = hygon_i8_gemm::RoundOutput<T>(value);
  }
}

}  // namespace infini::ops::hygon_dynamic_linear
