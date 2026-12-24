#ifndef INFINI_OPS_CUDA_DIV_KERNEL_CUH_
#define INFINI_OPS_CUDA_DIV_KERNEL_CUH_

#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

// Elementwise division, optionally by a scalar.  Mirrors the AddOp pattern:
// fp16/bf16 are computed in fp32 and rounded back once.
template <Device::Type kDev>
struct DivOp {
  static constexpr std::size_t num_inputs = 2;

  bool other_is_scalar;
  double scalar;

  template <typename T>
  __device__ __forceinline__ T operator()(const T& input,
                                          const T& other) const {
    if constexpr (IsFP16<kDev, T> || IsBFloat16<kDev, T>) {
      auto a = Caster<kDev>::template Cast<float>(input);
      auto b = other_is_scalar ? static_cast<float>(scalar)
                               : Caster<kDev>::template Cast<float>(other);
      return Caster<kDev>::template Cast<T>(a / b);
    } else if constexpr (std::is_same_v<T, float>) {
      float b = other_is_scalar ? static_cast<float>(scalar) : other;
      return __fdiv_rn(input, b);
    } else {
      T b = other_is_scalar ? static_cast<T>(scalar) : other;
      return input / b;
    }
  }
};

template <Device::Type kDev, typename T, unsigned int BLOCK_SIZE>
__global__ void DivKernel(T* __restrict__ out, const T* __restrict__ input,
                          const T* __restrict__ other,
                          const size_t* __restrict__ out_shape,
                          const size_t* __restrict__ input_shape,
                          const size_t* __restrict__ other_shape,
                          const ptrdiff_t* __restrict__ out_strides,
                          const ptrdiff_t* __restrict__ input_strides,
                          const ptrdiff_t* __restrict__ other_strides,
                          size_t output_size, size_t ndim, bool out_contiguous,
                          bool input_contiguous, bool other_contiguous,
                          bool other_is_scalar, double scalar) {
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
    DivOp<kDev> op{other_is_scalar, scalar};
    out[out_idx] = op(input[input_idx], other[other_idx]);
  }
}

}  // namespace infini::ops


#endif  // INFINI_OPS_CUDA_DIV_KERNEL_CUH_
