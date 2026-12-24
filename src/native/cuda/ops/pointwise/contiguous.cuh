#pragma once

#include <cstddef>

#include "native/cuda/caster.cuh"
#include "native/cuda/ops/pointwise/strided_indexing.cuh"

namespace infini::ops::contiguous_pointwise {

template <Device::Type DeviceType, typename T, typename Function>
__global__ void Apply(const T* input, T* out, size_t count, Function function) {
  using Convert = Caster<DeviceType>;
  for (size_t i = size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < count;
       i += size_t{gridDim.x} * blockDim.x) {
    out[i] = function(input[i], i, Convert{});
  }
}

template <Device::Type DeviceType, typename T, typename Function>
__global__ void ApplyStrided(const T* input, T* out, size_t count,
                             Function function,
                             pointwise_indexing::Layout layout) {
  using Convert = Caster<DeviceType>;
  for (size_t i = size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < count;
       i += size_t{gridDim.x} * blockDim.x) {
    size_t input_offset, output_offset;
    layout.Offsets(i, input_offset, output_offset);
    out[output_offset] = function(input[input_offset], i, Convert{});
  }
}

}  // namespace infini::ops::contiguous_pointwise
