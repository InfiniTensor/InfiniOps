#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace infini::ops::nvidia_gelu_detail {
namespace {

__device__ __forceinline__ float GeluTanhF32(float v) {
  const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  return 0.5f * v * (1.0f + tanhf(inner));
}

__global__ void GeluTanhBf16Vec8Kernel(const uint4* input, uint4* out,
                                       std::size_t nvec) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < nvec; i += step) {
    const uint4 iv = input[i];
    uint4 ov;
    const auto* ib = reinterpret_cast<const __nv_bfloat162*>(&iv);
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(ib[j]);
      ob[j] = __floats2bfloat162_rn(GeluTanhF32(f.x), GeluTanhF32(f.y));
    }
    out[i] = ov;
  }
}

}  // namespace

void LaunchGeluTanhBf16Vec8(const void* input, void* out, std::size_t count,
                            cudaStream_t stream) {
  const std::size_t nvec = count >> 3;
  if (nvec == 0) return;
  constexpr unsigned kThreads = 256;
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>((nvec + kThreads - 1) / kThreads, 65535));
  GeluTanhBf16Vec8Kernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const uint4*>(input), static_cast<uint4*>(out), nvec);
}

}  // namespace infini::ops::nvidia_gelu_detail
