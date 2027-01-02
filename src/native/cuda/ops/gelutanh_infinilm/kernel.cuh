#ifndef INFINI_OPS_CUDA_GELUTANH_INFINILM_KERNEL_CUH_
#define INFINI_OPS_CUDA_GELUTANH_INFINILM_KERNEL_CUH_

#include <cmath>
#include <cstddef>
#include <type_traits>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

namespace {

template <Device::Type kDev, typename T>
__device__ __forceinline__ T GeluTanhApprox(T x) {
  if constexpr (std::is_same_v<T, double>) {
    const double v = x;
    const double inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
    return 0.5 * v * (1.0 + tanh(inner));
  } else {
    const float v = Caster<kDev>::template Cast<float>(x);
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    const float y = 0.5f * v * (1.0f + tanhf(inner));
    return Caster<kDev>::template Cast<T>(y);
  }
}

}  // namespace

template <Device::Type kDev, typename T, unsigned int block_size>
__global__ void GelutanhInfinilmKernel(
    T* __restrict__ out, const T* __restrict__ input,
    const size_t* __restrict__ out_shape,
    const size_t* __restrict__ input_shape,
    const ptrdiff_t* __restrict__ out_strides,
    const ptrdiff_t* __restrict__ input_strides, size_t output_size,
    size_t ndim, bool out_contiguous, bool input_contiguous) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < output_size) {
    size_t out_idx =
        out_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, out_strides);
    size_t input_idx =
        input_contiguous ? idx
                         : IndexToOffset(idx, ndim, input_shape, input_strides);
    out[out_idx] = GeluTanhApprox<kDev>(input[input_idx]);
  }
}

template <Device::Type kDev, typename T>
__global__ void GelutanhContiguousVec8Kernel(uint4* __restrict__ out,
                                             const uint4* __restrict__ input,
                                             size_t nvec) {
  const size_t start =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = start; i < nvec; i += step) {
    const uint4 iv = input[i];
    uint4 ov;
    const auto* ib = reinterpret_cast<const T*>(&iv);
    auto* ob = reinterpret_cast<T*>(&ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      ob[j] = GeluTanhApprox<kDev>(ib[j]);
    }
    out[i] = ov;
  }
}

}  // namespace infini::ops

#endif
