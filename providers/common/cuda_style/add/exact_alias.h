#pragma once

#include "submission.h"

namespace infini::ops::cuda_style {

// The public contract admits only an exact non-broadcast output alias. Data
// pointers intentionally have no restrict qualifier: input, other and output
// may all name the same element. Arithmetic stays in the frozen AddOp.
template <Device::Type device, class Storage, unsigned BlockSize>
__global__ void add_exact_alias(
    Storage *out, const Storage *input, const Storage *other,
    const std::size_t *out_shape, const std::size_t *input_shape,
    const std::size_t *other_shape, const std::ptrdiff_t *out_strides,
    const std::ptrdiff_t *input_strides, const std::ptrdiff_t *other_strides,
    std::size_t elements, std::size_t rank, bool out_contiguous,
    bool input_contiguous, bool other_contiguous, double alpha) {
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements)
    return;
  const auto output_index = out_contiguous ? index : IndexToOffset(index, rank, out_shape, out_strides);
  const auto input_index = input_contiguous ? index : IndexToOffset(index, rank, input_shape, input_strides);
  const auto other_index = other_contiguous ? index : IndexToOffset(index, rank, other_shape, other_strides);
  out[output_index] = AddOp<device>{alpha}(input[input_index], other[other_index]);
}

struct ExactAliasAddKernelPolicy : AddKernelPolicy {
  template <Device::Type device, class Storage, int size, class Stream, class... Args>
  static void launch(dim3 grid, dim3 block, Stream stream, Storage *out,
                     const Storage *input, const Storage *other, Args... args) {
    // Bindings may change after preparation. This selects only a launch entry;
    // it never selects a provider, allocates resources or retries device work.
    if (out == input || out == other) {
      add_exact_alias<device, Storage, size><<<grid, block, 0, stream>>>(out, input, other, args...);
    } else {
      AddKernelPolicy::template launch<device, Storage, size>(grid, block, stream,
                                                            out, input, other, args...);
    }
  }
};

template <class Backend>
using ExactAliasAddSubmission = BinarySubmission<Backend, ExactAliasAddKernelPolicy>;

} // namespace infini::ops::cuda_style
