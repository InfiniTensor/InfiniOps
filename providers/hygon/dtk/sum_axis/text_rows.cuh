#pragma once

#include <infini/ops/contracts/sum.h>
#include <cuda_runtime.h>

namespace infini::ops::hygon {
namespace {

// One block stages consecutive columns of one row. Only the first thread
// adds, in the same order as sum_axis, including the initial +0.
template <unsigned Threads, unsigned Tile = 4 * Threads>
__global__ void sum_text_rows(const float *input, float *out, unsigned width) {
  static_assert(Tile % Threads == 0 && 5120 % Tile == 0 && (Tile == 5120 || 4096 % Tile == 0));
  __shared__ float tile[Tile];
  const unsigned lane = threadIdx.x;
  const unsigned row = blockIdx.x;
  float value = 0;
  for (unsigned start = 0; start < width; start += Tile) {
#pragma unroll
    for (unsigned i = 0; i < Tile / Threads; ++i) {
      const unsigned k = lane + i * Threads;
      tile[k] = input[row * width + start + k];
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll 32
      for (unsigned k = 0; k < Tile; ++k)
        value += tile[k];
    }
    __syncthreads();
  }
  if (lane == 0) out[row] = value;
}

// The caller has validated contiguous FP32 tensors and a single axis.
// Match [T,W] and [1,T,W] only. At most 1024 * 4096 elements are indexed.
bool launch_text_rows(const contracts::Sum::Args &a, std::size_t count,
                      std::size_t width, std::size_t inner, cudaStream_t stream) {
  if (inner != 1 || !((width == 4096 && count >= 256 && count <= 1024) ||
                      (width == 5120 && count >= 96 && count <= 512)))
    return false;
  const auto rank = a.input.ndim();
  if (!(rank == 2 || (rank == 3 && a.input.size(0) == 1)) ||
      a.input.size(rank - 1) != width)
    return false;

  const auto *input = static_cast<const float *>(a.input.data());
  auto *out = static_cast<float *>(const_cast<void *>(a.out.data()));
  const auto rows = static_cast<unsigned>(count);
  // A full 20 KiB row saves barriers for small batches. Use smaller tiles
  // and blocks as the number of concurrently scheduled rows grows.
  if (width == 5120 && rows <= 224)
    sum_text_rows<256, 5120><<<rows, 256, 0, stream>>>(input, out, 5120);
  else if (rows <= 512)
    sum_text_rows<256><<<rows, 256, 0, stream>>>(input, out, static_cast<unsigned>(width));
  else
    sum_text_rows<128><<<rows, 128, 0, stream>>>(input, out, static_cast<unsigned>(width));
  return true;
}

} // namespace
} // namespace infini::ops::hygon
