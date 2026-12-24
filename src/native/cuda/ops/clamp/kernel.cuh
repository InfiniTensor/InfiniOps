#pragma once

#include <cmath>
#include <cstddef>

#include "native/cuda/caster.cuh"

namespace infini::ops::cuda_clamp_detail {

template <Device::Type DeviceType, typename T>
__global__ void ClampValues(const T* input, T* output, std::size_t count,
                            const T* lower_tensor, const T* upper_tensor,
                            float lower, float upper) {
  using Convert = Caster<DeviceType>;
  if (lower_tensor) lower = Convert::template Cast<float>(*lower_tensor);
  if (upper_tensor) upper = Convert::template Cast<float>(*upper_tensor);
  for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < count; i += std::size_t{gridDim.x} * blockDim.x) {
    float value = Convert::template Cast<float>(input[i]);
    if (value < lower || isnan(lower)) value = lower;
    if (value > upper || isnan(upper)) value = upper;
    output[i] = Convert::template Cast<T>(value);
  }
}

}  // namespace infini::ops::cuda_clamp_detail
