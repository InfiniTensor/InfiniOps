#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "native/cuda/nvidia/ops/tanh/kernel.h"

namespace infini::ops::nvidia_tanh_detail {
namespace {

template <typename T>
__device__ __forceinline__ T EvalTanh(T value);

template <>
__device__ __forceinline__ float EvalTanh<float>(float value) {
  return tanhf(value);
}

template <>
__device__ __forceinline__ double EvalTanh<double>(double value) {
  return tanh(value);
}

template <>
__device__ __forceinline__ __half EvalTanh<__half>(__half value) {
  return __float2half_rn(tanhf(__half2float(value)));
}

template <>
__device__ __forceinline__ __nv_bfloat16
EvalTanh<__nv_bfloat16>(__nv_bfloat16 value) {
  return __float2bfloat16_rn(tanhf(__bfloat162float(value)));
}

__global__ void TanhBf16Vec8Kernel(const uint4* input, uint4* out,
                                   std::size_t nvec) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < nvec; i += step) {
    uint4 v = input[i];
    __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&v);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      b[j] = __float2bfloat16_rn(tanhf(__bfloat162float(b[j])));
    }
    out[i] = v;
  }
}

template <typename T>
__global__ void TanhContiguousKernel(const T* input, T* out,
                                     std::size_t count) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < count; i += step) {
    out[i] = EvalTanh<T>(input[i]);
  }
}

template <typename T>
__global__ void TanhStridedKernel(const T* input, T* out, Layout layout,
                                  std::size_t count) {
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
    out[out_offset] = EvalTanh<T>(input[input_offset]);
  }
}

template <typename T>
void Submit(const void* input, void* out, const Layout* layout,
            std::size_t count, cudaStream_t stream) {
  constexpr unsigned kThreads = 256;
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>((count + kThreads - 1) / kThreads, 65535));
  if (!layout) {
    TanhContiguousKernel<T><<<blocks, kThreads, 0, stream>>>(
        static_cast<const T*>(input), static_cast<T*>(out), count);
  } else {
    TanhStridedKernel<T><<<blocks, kThreads, 0, stream>>>(
        static_cast<const T*>(input), static_cast<T*>(out), *layout, count);
  }
}

}  // namespace

void LaunchTanh(const void* input, void* out, DataType dtype,
                const Layout* layout, std::size_t count, cudaStream_t stream) {
  if (!count) return;
  if (!layout && dtype == DataType::kBFloat16 && (count % 8 == 0) &&
      (reinterpret_cast<std::uintptr_t>(input) % 16 == 0) &&
      (reinterpret_cast<std::uintptr_t>(out) % 16 == 0)) {
    const std::size_t nvec = count >> 3;
    constexpr unsigned kThreads = 256;
    const auto blocks = static_cast<unsigned>(
        std::min<std::size_t>((nvec + kThreads - 1) / kThreads, 65535));
    TanhBf16Vec8Kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const uint4*>(input), static_cast<uint4*>(out), nvec);
    return;
  }
  switch (dtype) {
    case DataType::kFloat16:
      Submit<__half>(input, out, layout, count, stream);
      break;
    case DataType::kBFloat16:
      Submit<__nv_bfloat16>(input, out, layout, count, stream);
      break;
    case DataType::kFloat32:
      Submit<float>(input, out, layout, count, stream);
      break;
    case DataType::kFloat64:
      Submit<double>(input, out, layout, count, stream);
      break;
    default:
      std::fprintf(stderr, "%s:%d (%s): NVIDIA `Tanh` unsupported dtype.\n",
                   __FILE__, __LINE__, __func__);
      assert(false && "NVIDIA `Tanh` unsupported dtype");
      std::abort();
  }
}

}  // namespace infini::ops::nvidia_tanh_detail
