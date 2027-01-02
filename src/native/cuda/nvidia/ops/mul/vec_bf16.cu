#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace infini::ops::nvidia_mul_detail {
namespace {

__global__ void MulBf16Vec8Kernel(const uint4* a, const uint4* b, uint4* out,
                                  std::size_t nvec) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < nvec; i += step) {
    const uint4 av = a[i];
    const uint4 bv = b[i];
    uint4 ov;
    const auto* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
    const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 af = __bfloat1622float2(ab[j]);
      const float2 bf = __bfloat1622float2(bb[j]);
      ob[j] = __floats2bfloat162_rn(af.x * bf.x, af.y * bf.y);
    }
    out[i] = ov;
  }
}

__global__ void MulBf16BroadcastScalarVec8Kernel(const uint4* a,
                                                 const __nv_bfloat16* b_scalar,
                                                 uint4* out, std::size_t nvec) {
  const float s = __bfloat162float(b_scalar[0]);
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < nvec; i += step) {
    const uint4 av = a[i];
    uint4 ov;
    const auto* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 af = __bfloat1622float2(ab[j]);
      ob[j] = __floats2bfloat162_rn(af.x * s, af.y * s);
    }
    out[i] = ov;
  }
}

}  // namespace

void LaunchMulBf16Vec8(const void* a, const void* b, void* out,
                       std::size_t count, cudaStream_t stream) {
  const std::size_t nvec = count >> 3;
  if (nvec == 0) return;
  constexpr unsigned kThreads = 256;
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>((nvec + kThreads - 1) / kThreads, 65535));
  MulBf16Vec8Kernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const uint4*>(a), static_cast<const uint4*>(b),
      static_cast<uint4*>(out), nvec);
}

void LaunchMulBf16BroadcastScalarVec8(const void* a, const void* b_scalar,
                                      void* out, std::size_t count,
                                      cudaStream_t stream) {
  const std::size_t nvec = count >> 3;
  if (nvec == 0) return;
  constexpr unsigned kThreads = 256;
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>((nvec + kThreads - 1) / kThreads, 65535));
  MulBf16BroadcastScalarVec8Kernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const uint4*>(a), static_cast<const __nv_bfloat16*>(b_scalar),
      static_cast<uint4*>(out), nvec);
}

}  // namespace infini::ops::nvidia_mul_detail
