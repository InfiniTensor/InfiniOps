#ifndef INFINI_OPS_CUDA_TANH_KERNEL_CUH_
#define INFINI_OPS_CUDA_TANH_KERNEL_CUH_

#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

// Elementwise tanh.  fp16/bf16 upcast to fp32 for the transcendental, then
// round back once, matching torch semantics closely enough for softcapping.
template <Device::Type kDev>
struct TanhOp {
  static constexpr std::size_t num_inputs = 1;

  template <typename T>
  __device__ __forceinline__ T operator()(const T& input) const {
    if constexpr (IsFP16<kDev, T> || IsBFloat16<kDev, T>) {
      auto x = Caster<kDev>::template Cast<float>(input);
      return Caster<kDev>::template Cast<T>(tanhf(x));
    } else if constexpr (std::is_same_v<T, float>) {
      return tanhf(input);
    } else {
      return static_cast<T>(tanhf(static_cast<float>(input)));
    }
  }
};

template <Device::Type kDev, typename T, unsigned int BLOCK_SIZE>
__global__ void TanhKernel(T* __restrict__ out, const T* __restrict__ input,
                           const size_t* __restrict__ out_shape,
                           const size_t* __restrict__ input_shape,
                           const ptrdiff_t* __restrict__ out_strides,
                           const ptrdiff_t* __restrict__ input_strides,
                           size_t output_size, size_t ndim, bool out_contiguous,
                           bool input_contiguous) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < output_size) {
    size_t out_idx =
        out_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, out_strides);
    size_t input_idx =
        input_contiguous ? idx
                         : IndexToOffset(idx, ndim, input_shape, input_strides);
    out[out_idx] = TanhOp<kDev>{}(input[input_idx]);
  }
}

}  // namespace infini::ops


#endif  // INFINI_OPS_CUDA_TANH_KERNEL_CUH_
