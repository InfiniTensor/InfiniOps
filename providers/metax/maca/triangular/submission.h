#pragma once

#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "device_kernel.cuh"

namespace infini::ops::metax::triangular {

inline const char *launch_rejection(int ordinal, mcStream_t stream) {
  int current = -1;
  if (mcGetDevice(&current) != mcSuccess || current != ordinal)
    return "MetaX triangular mask requires the active tensor device";
  mcCtx_t active{};
  if (mcCtxGetCurrent(&active) != mcSuccess || !active)
    return "MetaX triangular mask requires an active native context";
  if (stream) {
    mcCtx_t owner{};
    if (mcStreamGetCtx(stream, &owner) != mcSuccess || owner != active)
      return "MetaX triangular mask requires a stream in the active native context";
  }
  return nullptr;
}

template <typename T, bool Upper>
void launch(const Tensor &input, const Tensor &out, unsigned grid, unsigned threads,
            mcStream_t stream, const triangular_detail::Metadata &metadata) {
  triangular_detail::TriangularKernel<T, Upper><<<grid, threads, 0, stream>>>(
      static_cast<const T *>(input.data()),
      const_cast<T *>(static_cast<const T *>(out.data())), metadata);
}

template <bool Upper>
void submit(const Tensor &input, const Tensor &out, mcStream_t stream,
            const triangular_detail::Metadata &metadata) {
  if (metadata.elements == 0)
    return;
  if (const auto *reason = launch_rejection(input.device().index(), stream))
    throw std::invalid_argument(reason);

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
  const auto status = mcPeekAtLastError();
  if (status != mcSuccess)
    throw std::runtime_error(mcGetErrorString(status));
}

} // namespace infini::ops::metax::triangular
