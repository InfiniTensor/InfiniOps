#pragma once

#include <cuda_runtime.h>
#include "../../../common/triangular/device_kernel.cuh"

namespace infini::ops::nvidia_triangular {

template <class T, bool Upper>
void launch(const Tensor &input, const Tensor &out, triangular_detail::Metadata metadata,
            cudaStream_t stream) {
  constexpr unsigned threads = 256;
  const auto blocks = 1 + (metadata.elements - 1) / threads;
  const auto grid = static_cast<unsigned>(std::min<std::size_t>(blocks, 65535));
  triangular_detail::TriangularKernel<T, Upper><<<grid, threads, 0, stream>>>(
      static_cast<const T *>(input.data()), static_cast<T *>(const_cast<void *>(out.data())),
      metadata);
  const auto status = cudaPeekAtLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

template <bool Upper>
void submit(const Tensor &input, const Tensor &out, triangular_detail::Metadata metadata,
            cudaStream_t stream) {
  if (!metadata.elements)
    return;
  switch (input.element_size()) {
  case 1: launch<std::uint8_t, Upper>(input, out, metadata, stream); break;
  case 2: launch<std::uint16_t, Upper>(input, out, metadata, stream); break;
  case 4: launch<std::uint32_t, Upper>(input, out, metadata, stream); break;
  case 8: launch<std::uint64_t, Upper>(input, out, metadata, stream); break;
  default: throw std::invalid_argument("triangular unsupported element size");
  }
}

} // namespace infini::ops::nvidia_triangular
