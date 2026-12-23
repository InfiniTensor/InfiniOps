#pragma once
#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/ops/silu_and_mul/kernel.cuh"
namespace infini::ops::hygon_silu_contiguous {
template <class T>
__global__ void Rows(T* out, const T* input, unsigned hidden) {
  const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= hidden) return;
  const size_t row = blockIdx.y;
  const float gate = Caster<Device::Type::kHygon>::template Cast<float>(
      input[row * 2 * hidden + column]);
  const float up = Caster<Device::Type::kHygon>::template Cast<float>(
      input[row * 2 * hidden + column + hidden]);
  const float sig = __frcp_rn(__fadd_rn(1.0f, __expf(-gate)));
  out[row * hidden + column] = Caster<Device::Type::kHygon>::template Cast<T>(
      __fmul_rn(__fmul_rn(gate, sig), up));
}
}  // namespace infini::ops::hygon_silu_contiguous
