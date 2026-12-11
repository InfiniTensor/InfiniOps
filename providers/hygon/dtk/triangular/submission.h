#pragma once

#include <cuda_runtime.h>

#include "device_kernel.cuh"

namespace infini::ops::hygon::triangular {

template <class T, bool Upper>
void launch(const Tensor &input, const Tensor &out, unsigned grid, unsigned threads,
            cudaStream_t stream, const triangular_detail::Metadata &metadata) {
  triangular_detail::TriangularKernel<T, Upper><<<grid, threads, 0, stream>>>(
      static_cast<const T *>(input.data()),
      const_cast<T *>(static_cast<const T *>(out.data())), metadata);
}

template <bool Upper>
void submit(const Tensor &input, const Tensor &out, cudaStream_t stream,
            const triangular_detail::Metadata &metadata) {
  if (!metadata.elements)
    return;

  constexpr unsigned threads = 256;
  const auto blocks = 1 + (metadata.elements - 1) / threads;
  const auto grid = static_cast<unsigned>(std::min<std::size_t>(blocks, 65535));
  switch (input.element_size()) {
  case 1: launch<std::uint8_t, Upper>(input, out, grid, threads, stream, metadata); break;
  case 2: launch<std::uint16_t, Upper>(input, out, grid, threads, stream, metadata); break;
  case 4: launch<std::uint32_t, Upper>(input, out, grid, threads, stream, metadata); break;
  case 8: launch<std::uint64_t, Upper>(input, out, grid, threads, stream, metadata); break;
  default: throw std::invalid_argument("triangular unsupported element size");
  }
  const auto status = cudaPeekAtLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

} // namespace infini::ops::hygon::triangular
