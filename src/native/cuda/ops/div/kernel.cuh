#ifndef INFINI_OPS_CUDA_DIV_KERNEL_CUH_
#define INFINI_OPS_CUDA_DIV_KERNEL_CUH_

#include "data_type.h"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <Device::Type kDev>
struct DivOp {
  static constexpr std::size_t num_inputs = 2;

  template <typename T>
  __device__ __forceinline__ T operator()(const T& input,
                                          const T& other) const {
    static_assert(std::is_same_v<T, float> || IsFP16<kDev, T> ||
                  IsBFloat16<kDev, T>);
    const float a = Caster<kDev>::template Cast<float>(input);
    const float b = Caster<kDev>::template Cast<float>(other);
    return Caster<kDev>::template Cast<T>(a / b);
  }
};

template <Device::Type kDev, typename T, unsigned int BLOCK_SIZE>
__global__ void DivKernel(T* out, const T* input, const T* other,
                          const size_t* out_shape, const ptrdiff_t* out_strides,
                          const ptrdiff_t* input_strides,
                          const ptrdiff_t* other_strides, size_t output_size,
                          size_t ndim, bool out_contiguous,
                          bool input_contiguous, bool other_contiguous) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= output_size) return;

  const size_t out_idx =
      out_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, out_strides);
  const size_t input_idx =
      input_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, input_strides);
  const size_t other_idx =
      other_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, other_strides);
  out[out_idx] = DivOp<kDev>{}(input[input_idx], other[other_idx]);
}

}  // namespace infini::ops

#endif
