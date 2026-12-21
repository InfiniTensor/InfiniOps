#pragma once
#include "native/cuda/mars/caster.cuh"

namespace infini::ops {
namespace {
// Keep the rounded residual in registers for both the sum and the output.
__global__ void MarsResidual4096(__hpcc_bfloat16* input,
                                 __hpcc_bfloat16* residual,
                                 const __hpcc_bfloat16* weight, float eps) {
  constexpr int Threads = 512;
  using B = __hpcc_bfloat16;
  constexpr int count = 4096 / Threads;
  constexpr int warps = Threads / 32;
  __shared__ float partial[warps];
  int t = threadIdx.x;
  input += size_t(blockIdx.x) * 4096;
  residual += size_t(blockIdx.x) * 4096;
  using I = int __attribute__((ext_vector_type(count / 2)));
  alignas(16) B a[count], b[count], w[count];
  input += t * count;
  residual += t * count;
  *reinterpret_cast<I*>(a) = *reinterpret_cast<const I*>(input);
  *reinterpret_cast<I*>(b) = *reinterpret_cast<const I*>(residual);
  *reinterpret_cast<I*>(w) = *reinterpret_cast<const I*>(weight + t * count);
  float ss = 0;
#pragma unroll
  for (int i = 0; i < count; ++i) {
    b[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    float x = __bfloat162float(b[i]);
    ss += x * x;
  }
  *reinterpret_cast<I*>(residual) = *reinterpret_cast<I*>(b);
#pragma unroll
  for (int j = 16; j > 0; j >>= 1)
    ss += __shfl_xor_sync(0xffffffffu, ss, j, 32);
  if (!(t & 31)) partial[t / 32] = ss;
  __syncthreads();
  float sum = 0;
#pragma unroll
  for (int j = 0; j < warps; ++j) sum += partial[j];
  float scale = rsqrtf(sum * (1.f / 4096) + eps);
#pragma unroll
  for (int i = 0; i < count; ++i)
    a[i] = __float2bfloat16(__bfloat162float(b[i]) * scale *
                            __bfloat162float(w[i]));
  *reinterpret_cast<I*>(input) = *reinterpret_cast<I*>(a);
}
}  // namespace
}  // namespace infini::ops
