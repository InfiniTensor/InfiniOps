#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "native/cuda/hygon/ops/i8_gemm/gemv_decode.cuh"
#include "native/cuda/hygon/ops/per_channel_quant_i8/quant_scale.cuh"
namespace infini::ops::hygon_dynamic_multirow {
using I4 = int __attribute__((ext_vector_type(4)));
template <class T>
__global__ __launch_bounds__(256) void CooperativeLinear(
    const T* __restrict__ x, const int8_t* __restrict__ w,
    const float* __restrict__ ws, T* __restrict__ y, int n) {
  __shared__ __align__(16) int8_t quant[16 * 512];
  __shared__ float scales[16];
  __shared__ __align__(16) I4 partial[4][64];
  const int tid = threadIdx.x, row = tid / 16, lane16 = tid % 16;
  const int lane = tid % 64, wave = tid / 64;
  float values[32], maximum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    auto pack = *reinterpret_cast<const hygon_dynamic_int8::QuantPack4<T>*>(
        x + row * 512 + lane16 * 4 + i * 64);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      values[i * 4 + j] =
          Caster<Device::Type::kHygon>::template Cast<float>(pack.v[j]);
      maximum = fmaxf(maximum, fabsf(values[i * 4 + j]));
    }
  }
  // Issue each wave's weights before quantization and the CTA barrier.
  long long weights[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int col = blockIdx.x * 16 + lane % 16,
        offset = wave * 128 + j * 32 + (lane / 16) * 8;
    weights[j] = 0;
    if (col < n) {
      uint64_t address = reinterpret_cast<uint64_t>(w + col * 512 + offset);
      asm volatile("global_load_dwordx2 %0, %1, off"
                   : "=&v"(weights[j])
                   : "v"(address)
                   : "memory");
    }
  }
  uint32_t a = __float_as_uint(maximum), b;
#define MAX16_DPP(ctrl)                                   \
  b = __builtin_amdgcn_mov_dpp(a, ctrl, 0xf, 0xf, false); \
  a = a > b ? a : b
  MAX16_DPP(0xb1);
  MAX16_DPP(0x4e);
  MAX16_DPP(0x141);
  MAX16_DPP(0x140);
#undef MAX16_DPP
  const float absmax = fmaxf(__uint_as_float(a), 1.e-10f);
  const float inverse = 127.f / absmax;
  if (lane16 == 0) scales[row] = hygon_dynamic_int8::Divide127(absmax);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int q = __float2int_rn(values[i * 4 + j] * inverse);
      packed |= uint32_t(uint8_t(min(max(q, -127), 127))) << (j * 8);
    }
    reinterpret_cast<uint32_t*>(
        quant)[row * 128 + ((lane16 + i * 16) ^ ((row & 7) * 2))] = packed;
  }
  asm volatile("s_waitcnt vmcnt(0)" : : : "memory");
  __syncthreads();
  const int mr = lane % 16, nc = blockIdx.x * 16 + lane % 16,
            kg = (lane / 16) * 8;
  I4 sum{};
#pragma unroll
  for (int start = wave * 128; start < (wave + 1) * 128; start += 128) {
    long long av[4], bv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int offset = start + j * 32 + kg;
      av[j] = *reinterpret_cast<const long long*>(
          reinterpret_cast<const uint32_t*>(quant) + mr * 128 +
          ((offset / 4) ^ ((mr & 7) * 2)));
      bv[j] = weights[j];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
      sum = __builtin_amdgcn_mmac_i32_16x16x32i8(av[j], bv[j], sum);
  }
  partial[wave][lane] = sum;
  __syncthreads();
  if (wave) return;
#pragma unroll
  for (int other = 1; other < 4; ++other) sum += partial[other][lane];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int col = blockIdx.x * 16 + tid / 16 + j * 4;
    if (col < n) {
      float joint = __fmul_rn(scales[mr], ws[col]);
      asm volatile("" : "+v"(joint));
      float value = __fmul_rn(float(sum[j]), joint);
      asm volatile("" : "+v"(value));
      y[mr * n + col] = hygon_i8_gemm::RoundOutput<T>(value);
    }
  }
}

}  // namespace infini::ops::hygon_dynamic_multirow
