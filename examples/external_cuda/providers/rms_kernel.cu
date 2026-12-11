#include "launch.h"
#include <cuda_runtime.h>
#include <stdexcept>
namespace external_rms {
namespace {
// Deliberately simple independent example: one CUDA thread per row. The
// normalization reduction completes before any write, so exact alias is safe.
// This source SDK example makes no performance or mixed-dtype claim.
__global__ void rows(const float *input, const float *weight, float *output,
                     std::size_t count, std::size_t heads, std::size_t width,
                     std::size_t ib, std::size_t ih, std::size_t ob,
                     std::size_t oh, float eps) {
  const std::size_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= count)
    return;
  const auto in_offset = (row / heads) * ib + (row % heads) * ih;
  const auto out_offset = (row / heads) * ob + (row % heads) * oh;
  float square_sum = 0;
  for (std::size_t col = 0; col < width; ++col) {
    const auto x = input[in_offset + col];
    square_sum += x * x;
  }
  const float scale = 1.0f / sqrtf(square_sum / width + eps);
  for (std::size_t col = 0; col < width; ++col)
    output[out_offset + col] = input[in_offset + col] * scale * weight[col];
}
} // namespace
void launch(const float *input, const float *weight, float *output,
            std::size_t batches, std::size_t heads, std::size_t width,
            std::size_t ib, std::size_t ih, std::size_t ob, std::size_t oh,
            float eps, cudaStream_t stream) {
  const auto threads =
      launch_threads(); // Real cross-language helper dependency.
  const auto count = batches * heads;
  if (!count)
    return; // Canonical empty batch/head is a no-op, not a zero-grid launch.
  rows<<<static_cast<unsigned>((count + threads - 1) / threads), threads, 0,
         stream>>>(input, weight, output, count, heads, width, ib, ih, ob, oh,
                   eps);
  const auto error = cudaGetLastError();
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace external_rms
