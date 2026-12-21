#ifndef INFINI_OPS_MOORE_ADD_KERNEL_CUH_
#define INFINI_OPS_MOORE_ADD_KERNEL_CUH_

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/ops/add/kernel.cuh"

namespace infini::ops {

namespace moore_add_detail {
template <typename T>
__global__ void Contiguous(const T* input, const T* other, T* out, size_t size,
                           double alpha) {
  const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < size)
    out[index] = AddOp<Device::Type::kMoore>{alpha}(input[index], other[index]);
}

// Each aligned load or store covers eight BF16 columns. Read both
// operands before the store so that the output may alias the full input.
template <typename T>
struct alignas(16) Pack {
  T values[8];
};
template <typename T>
__global__ void AddRowBias(const T* input, const T* bias, T* out,
                           size_t width) {
  const size_t column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= width) return;
  const size_t offset = blockIdx.y * width + column;
  auto x = reinterpret_cast<const Pack<T>*>(input)[offset];
  const auto y = reinterpret_cast<const Pack<T>*>(bias)[column];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    x.values[i] = AddOp<Device::Type::kMoore>{1.0}(x.values[i], y.values[i]);
  }
  reinterpret_cast<Pack<T>*>(out)[offset] = x;
}

template <typename T>
__global__ void BroadcastRows(const T* input, const T* other, T* out,
                              size_t inner, size_t repeats,
                              bool broadcast_input, double alpha) {
  const size_t row = blockIdx.x;
  const size_t broadcast_row = row / repeats;
  const size_t input_offset = (broadcast_input ? broadcast_row : row) * inner;
  const size_t other_offset = (broadcast_input ? row : broadcast_row) * inner;
  for (size_t column = threadIdx.x; column < inner; column += blockDim.x)
    out[row * inner + column] = AddOp<Device::Type::kMoore>{alpha}(
        input[input_offset + column], other[other_offset + column]);
}
}  // namespace moore_add_detail

}  // namespace infini::ops

#endif
