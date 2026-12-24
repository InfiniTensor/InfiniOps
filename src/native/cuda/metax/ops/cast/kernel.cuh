#pragma once

#include <cstddef>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/pointwise/strided_indexing.cuh"

namespace infini::ops::metax_cast_detail {

template <typename Input, typename Output>
__global__ void Convert(const Input* input, Output* output, std::size_t count) {
  for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < count; i += std::size_t{gridDim.x} * blockDim.x) {
    output[i] = Caster<Device::Type::kMetax>::template Cast<Output>(input[i]);
  }
}

template <typename Input, typename Output>
__global__ void ConvertStrided(const Input* input, Output* output,
                               std::size_t count,
                               pointwise_indexing::Layout layout) {
  for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < count; i += std::size_t{gridDim.x} * blockDim.x) {
    std::size_t input_offset, output_offset;
    layout.Offsets(i, input_offset, output_offset);
    output[output_offset] = Caster<Device::Type::kMetax>::template Cast<Output>(
        input[input_offset]);
  }
}

}  // namespace infini::ops::metax_cast_detail
