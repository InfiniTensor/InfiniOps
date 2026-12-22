#pragma once
#include <type_traits>

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/ops/silu_and_mul/kernel.cuh"
namespace infini::ops::hygon_silu_fastbits {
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
  const float value = __fmul_rn(__fmul_rn(gate, sig), up);
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const unsigned bits = __float_as_uint(value);
    const unsigned rounded = (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
    out[row * hidden + column] =
        __ushort_as_bfloat16(static_cast<unsigned short>(
            (bits & 0x7fffffffU) > 0x7f800000U ? 0x7fffU : rounded));
  } else
    out[row * hidden + column] =
        Caster<Device::Type::kHygon>::template Cast<T>(value);
}
}  // namespace infini::ops::hygon_silu_fastbits
