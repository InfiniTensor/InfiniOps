#ifndef INFINI_OPS_CUDA_MUL_KERNEL_CUH_
#define INFINI_OPS_CUDA_MUL_KERNEL_CUH_

#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <Device::Type kDev>
struct MulOp {
  static constexpr std::size_t num_inputs = 2;

  template <typename T>
  __device__ __forceinline__ T operator()(const T& input,
                                          const T& other) const {
    if constexpr (IsFP16<kDev, T> || IsBFloat16<kDev, T>) {
      auto input_float = Caster<kDev>::template Cast<float>(input);
      auto other_float = Caster<kDev>::template Cast<float>(other);
      return Caster<kDev>::template Cast<T>(input_float * other_float);
    } else if constexpr (std::is_same_v<T, float>) {
      return __fmul_rn(input, other);
    } else {
      return input * other;
    }
  }
};

template <Device::Type kDev, typename T, unsigned int BLOCK_SIZE>
__global__ void MulKernel(T* __restrict__ out, const T* __restrict__ input,
                          const T* __restrict__ other,
                          const size_t* __restrict__ out_shape,
                          const size_t* __restrict__ input_shape,
                          const size_t* __restrict__ other_shape,
                          const ptrdiff_t* __restrict__ out_strides,
                          const ptrdiff_t* __restrict__ input_strides,
                          const ptrdiff_t* __restrict__ other_strides,
                          size_t output_size, size_t ndim, bool out_contiguous,
                          bool input_contiguous, bool other_contiguous) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < output_size) {
    size_t out_idx =
        out_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, out_strides);
    size_t input_idx =
        input_contiguous ? idx
                         : IndexToOffset(idx, ndim, input_shape, input_strides);
    size_t other_idx =
        other_contiguous ? idx
                         : IndexToOffset(idx, ndim, other_shape, other_strides);

    out[out_idx] = MulOp<kDev>{}(input[input_idx], other[other_idx]);
  }
}

template <Device::Type kDev, typename T>
__global__ void MulContiguousVec8Kernel(const uint4* __restrict__ a,
                                        const uint4* __restrict__ b,
                                        uint4* __restrict__ out, size_t nvec) {
  const size_t start =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = start; i < nvec; i += step) {
    const uint4 av = a[i];
    const uint4 bv = b[i];
    uint4 ov;
    const auto* ab = reinterpret_cast<const T*>(&av);
    const auto* bb = reinterpret_cast<const T*>(&bv);
    auto* ob = reinterpret_cast<T*>(&ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float af = Caster<kDev>::template Cast<float>(ab[j]);
      const float bf = Caster<kDev>::template Cast<float>(bb[j]);
      ob[j] = Caster<kDev>::template Cast<T>(af * bf);
    }
    out[i] = ov;
  }
}

template <Device::Type kDev, typename T>
__global__ void MulBroadcastScalarVec8Kernel(const uint4* __restrict__ a,
                                             const T* __restrict__ s_ptr,
                                             uint4* __restrict__ out,
                                             size_t nvec) {
  const float sf = Caster<kDev>::template Cast<float>(s_ptr[0]);
  const size_t start =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = start; i < nvec; i += step) {
    const uint4 av = a[i];
    uint4 ov;
    const auto* ab = reinterpret_cast<const T*>(&av);
    auto* ob = reinterpret_cast<T*>(&ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float af = Caster<kDev>::template Cast<float>(ab[j]);
      ob[j] = Caster<kDev>::template Cast<T>(af * sf);
    }
    out[i] = ov;
  }
}

}  // namespace infini::ops

#endif
