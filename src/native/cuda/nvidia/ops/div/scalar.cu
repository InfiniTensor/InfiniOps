#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "native/cuda/nvidia/ops/div/kernel.h"

namespace infini::ops::nvidia_div_detail {
namespace {

template <typename T>
__device__ __forceinline__ T DivideScalar(T value, double denom) {
  return value / static_cast<T>(denom);
}

template <>
__device__ __forceinline__ __half DivideScalar(__half value, double denom) {
  return __float2half_rn(__half2float(value) / static_cast<float>(denom));
}

template <>
__device__ __forceinline__ __nv_bfloat16 DivideScalar(__nv_bfloat16 value,
                                                      double denom) {
  return __float2bfloat16_rn(__bfloat162float(value) /
                             static_cast<float>(denom));
}

__global__ void DivScalarBf16Vec8Kernel(const uint4* input, uint4* out,
                                        float denom, std::size_t nvec) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < nvec; i += step) {
    uint4 v = input[i];
    __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&v);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      b[j] = __float2bfloat16_rn(__bfloat162float(b[j]) / denom);
    }
    out[i] = v;
  }
}

template <typename T>
__global__ void DivScalarContiguousKernel(const T* input, T* out, double denom,
                                          std::size_t count) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < count; i += step) {
    out[i] = DivideScalar(input[i], denom);
  }
}

template <typename T>
__global__ void DivScalarStridedKernel(const T* input, T* out, Layout layout,
                                       double denom, std::size_t count) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t linear = start; linear < count; linear += step) {
    std::size_t remaining = linear;
    std::int64_t input_offset = 0, out_offset = 0;
    for (std::int64_t d = layout.ndim; d-- > 0;) {
      const auto coord = static_cast<std::int64_t>(
          remaining % static_cast<std::size_t>(layout.shape[d]));
      remaining /= static_cast<std::size_t>(layout.shape[d]);
      input_offset += coord * layout.input_strides[d];
      out_offset += coord * layout.out_strides[d];
    }
    out[out_offset] = DivideScalar(input[input_offset], denom);
  }
}

template <typename T>
void Submit(const void* input, void* out, const Layout* layout, double denom,
            std::size_t count, cudaStream_t stream) {
  constexpr unsigned kThreads = 256;
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>((count + kThreads - 1) / kThreads, 65535));
  if (!layout) {
    DivScalarContiguousKernel<T><<<blocks, kThreads, 0, stream>>>(
        static_cast<const T*>(input), static_cast<T*>(out), denom, count);
  } else {
    DivScalarStridedKernel<T><<<blocks, kThreads, 0, stream>>>(
        static_cast<const T*>(input), static_cast<T*>(out), *layout, denom,
        count);
  }
}

}  // namespace

void LaunchScalarDiv(const void* input, void* out, DataType dtype, double other,
                     const Layout* layout, std::size_t count,
                     cudaStream_t stream) {
  if (!count) return;
  if (!layout && dtype == DataType::kBFloat16 && (count % 8 == 0) &&
      (reinterpret_cast<std::uintptr_t>(input) % 16 == 0) &&
      (reinterpret_cast<std::uintptr_t>(out) % 16 == 0)) {
    const std::size_t nvec = count >> 3;
    constexpr unsigned kThreads = 256;
    const auto blocks = static_cast<unsigned>(
        std::min<std::size_t>((nvec + kThreads - 1) / kThreads, 65535));
    DivScalarBf16Vec8Kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const uint4*>(input), static_cast<uint4*>(out),
        static_cast<float>(other), nvec);
    return;
  }
  switch (dtype) {
    case DataType::kFloat16:
      Submit<__half>(input, out, layout, other, count, stream);
      break;
    case DataType::kBFloat16:
      Submit<__nv_bfloat16>(input, out, layout, other, count, stream);
      break;
    case DataType::kFloat32:
      Submit<float>(input, out, layout, other, count, stream);
      break;
    case DataType::kFloat64:
      Submit<double>(input, out, layout, other, count, stream);
      break;
    default:
      std::fprintf(stderr,
                   "%s:%d (%s): NVIDIA scalar `Div` unsupported dtype.\n",
                   __FILE__, __LINE__, __func__);
      assert(false && "NVIDIA scalar `Div` unsupported dtype");
      std::abort();
  }
}

}  // namespace infini::ops::nvidia_div_detail
