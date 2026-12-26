#pragma once

#include <mcr/mc_runtime.h>
#include <cstdint>

namespace infini::ops::metax {
namespace {
// Both dimensions are nonzero. Call with full 32-column tiles,
// one 32 x 8 block per tile and a separate dense destination.
// Transpose dense columns without floating point conversion. Each block
// reads 32 entire or partial columns; skew by one 32-bit word between rows.
__global__ void transpose_columns(std::uint16_t *__restrict__ dst,
                                  const std::uint16_t *__restrict__ src,
                                  unsigned rows, unsigned cols) {
  __shared__ std::uint16_t tile[32][34];
  const unsigned r = blockIdx.x * 32;
  const unsigned c = blockIdx.y * 32;
  const unsigned x = threadIdx.x;
#pragma unroll
  for (unsigned y = threadIdx.y; y < 32; y += 8)
    if (r + x < rows) tile[y][x] = src[(c + y) * rows + r + x];
  __syncthreads();
#pragma unroll
  for (unsigned y = threadIdx.y; y < 32; y += 8)
    if (r + y < rows) dst[(r + y) * cols + c + x] = tile[x][y];
}
} // namespace
} // namespace infini::ops::metax
