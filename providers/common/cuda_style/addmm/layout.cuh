#pragma once

#include <infini/ops/contracts/addmm.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>

namespace infini::ops::cuda_style {
namespace {
__global__ void addmm_scaled_copy(const float *src, float *dst, float scale, std::size_t count,
                                  std::size_t cols, std::size_t sr, std::size_t sc,
                                  std::size_t dr, std::size_t dc) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
    const auto r = i / cols, c = i % cols;
    dst[r * dr + c * dc] = scale == 0.f ? 0.f : scale * src[r * sr + c * sc];
  }
}

void addmm_copy(const Context &ctx, const Tensor &src, const Tensor &dst, float scale) {
  const auto blocks = std::min<std::size_t>((dst.numel() + 255) / 256, 65535);
  addmm_scaled_copy<<<blocks, 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
      static_cast<const float *>(src.data()), static_cast<float *>(const_cast<void *>(dst.data())),
      scale, dst.numel(), dst.size(1), src.ndim() == 2 && src.size(0) != 1 ? src.stride(0) : 0,
      src.ndim() && src.size(-1) != 1 ? src.stride(-1) : 0, dst.stride(0), dst.stride(1));
  if (const auto error = cudaPeekAtLastError(); error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace
} // namespace infini::ops::cuda_style
