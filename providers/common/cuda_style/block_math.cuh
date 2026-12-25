// Adapted from InfiniTensor/InfiniOps 4d32ac426fa190d467584be3139753c43ff393dd.
#ifndef INFINI_OPS_CUDA_OPS_BLOCK_MATH_CUH_
#define INFINI_OPS_CUDA_OPS_BLOCK_MATH_CUH_

#include <cmath>
#include <cstddef>
#include "native/cuda/caster.cuh"

namespace infini::ops {

// The dimension-independent kernels consume the same typed accessor
// interface on CUDA, DTK and MACA. This adapter is for dense tensors.
namespace block_math {
template<Device::Type DeviceType, class Data>
struct Dense {
  void* data;
  bool fp32;
  std::size_t sizes[4]{};
  explicit Dense(const Tensor& t)
      : data(const_cast<void*>(t.data())), fp32(t.dtype() == DataType::kFloat32) {
    for (std::size_t i = 0; i < t.ndim(); ++i) sizes[i] = t.size(i);
  }
  __device__ float read(std::size_t i) const {
    if (fp32) return static_cast<const float*>(data)[i];
    return Caster<DeviceType>::template Cast<float>(static_cast<const Data*>(data)[i]);
  }
  __device__ float rounded(float v) const {
    return Caster<DeviceType>::template Cast<float>(Caster<DeviceType>::template Cast<Data>(v));
  }
  __device__ void write(std::size_t i, float v) const {
    static_cast<Data*>(data)[i] = Caster<DeviceType>::template Cast<Data>(v);
  }
};
template<class T>
struct Indices {
  const T* values;
  __device__ T read(std::size_t i) const { return values[i]; }
};
} // namespace block_math

// Shared exponential for block attention and top-k masking.
//
// The Triton reference lowers `tl.exp()` to the `ex2.approx.f32` instruction
// of the GPU, and `exp2f()` compiles to that same instruction. This is
// therefore the same operation as the reference's, which keeps the softmax
// weights and the gate within an ulp of it; a correctly rounded `expf()`
// would be a different function. Keep the expression and the constant as
// they are.
__device__ __forceinline__ float FastExp(float x) {
  return exp2f(x * 1.4426950408889634f);
}

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_OPS_BLOCK_MATH_CUH_
