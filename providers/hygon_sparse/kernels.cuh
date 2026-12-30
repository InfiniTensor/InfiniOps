#pragma once
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

namespace {
__global__ void bounds(int rows, int width, int groups, const int* requests,
                       const int* lengths, int* starts, int* ends,
                       int* maxima) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int g = requests[r];
  int length = g >= 0 && g < groups ? min(width, max(0, lengths[r])) : 0;
  starts[r] = length ? g * width : 0;
  ends[r] = starts[r] + length;
  if (length) atomicMax(maxima + g, length);
}

__device__ int physical(const int* pages, int cols, int size, int pool, int g,
                        int j) {
  if (j / size >= cols) return -1;
  int64_t p = int64_t(pages[int64_t(g) * cols + j / size]) * size + j % size;
  return p >= 0 && p < pool ? int(p) : -1;
}

// Repack each logical K once for the tile. A row is 17 dwords and is
// therefore not necessarily aligned for a 16-byte vector load.
__global__ void gather(int width, int cols, int size, int pool,
                       const uint32_t* keys, const int* pages,
                       const int* maxima, uint32_t* data, int* scales) {
  int g = blockIdx.y;
  int j = blockIdx.x * 16 + threadIdx.x / 16;
  if (j >= maxima[g]) return;
  int p = physical(pages, cols, size, pool, g, j);
  int i = g * width + j;
  int d = threadIdx.x % 16;
  data[int64_t(i) * 16 + d] = p < 0 ? 0 : keys[int64_t(p) * 17 + d];
  if (!d) scales[i] = p < 0 ? 0 : keys[int64_t(p) * 17 + 16];
}

// Gather only the published positions. Avoid a [rows, compact_width]
// int64 gather map, a second score copy and a separate masking pass.
__global__ void compact(int width, int cols, int size, int pool,
                        const int* pages, const int* requests, const int* ends,
                        const int* starts, const int* ids, int blocks,
                        int block_size, const float* scores, int64_t stride,
                        float* out) {
  int64_t r = blockIdx.y;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= blocks * block_size) return;
  int b = ids[r * blocks + i / block_size];
  int64_t j = int64_t(b) * block_size + i % block_size;
  bool ok = j >= 0 && j < width && j < ends[r] - starts[r] &&
            physical(pages, cols, size, pool, requests[r], int(j)) >= 0;
  out[r * blocks * block_size + i] = ok ? scores[r * stride + j] : -INFINITY;
}

__global__ void mask(int width, int cols, int size, int pool, const int* pages,
                     const int* requests, const int* ends, const int* starts,
                     float* scores) {
  int i = blockIdx.y;
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < width && (j >= ends[i] - starts[i] ||
                    physical(pages, cols, size, pool, requests[i], j) < 0))
    scores[int64_t(i) * width + j] = -INFINITY;
}

// Select one destination per physical row, preserving attention order even
// for shared prefixes. A separate launch publishes all owners before unpack.
__global__ void remap(int n, int count, int local, int k, int pool,
                      const int* ids, int* owners, int* joint) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int p = ids[i], dst = -1;
  if (p >= 0 && p < pool) {
    int old = atomicCAS(owners + p, -1, i);
    dst = local + (old < 0 ? i : old);
  }
  joint[(i / k + 1) * count - k + i % k] = dst;
}

__global__ void unpack(int n, int pool, const int* ids, const int* owners,
                       const uint8_t* packed, hip_bfloat16* dst) {
  int i = blockIdx.x * 4 + threadIdx.x / 64;
  if (i >= n) return;
  int p = ids[i];
  if (p < 0 || p >= pool || owners[p] != i) return;
  const uint8_t* row = packed + int64_t(p) * 288;
  // Eight adjacent values share one group-16 E4M3 scale. Each wave
  // reads a 256-byte row and writes one 16-byte vector per lane.
  int lane = threadIdx.x % 64;
  unsigned v = row[256 + lane / 2];
  float scale = v < 8 ? v / 512.f : __uint_as_float((v + (120u << 3)) << 20);
  uint32_t codes;
  __builtin_memcpy(&codes, row + lane * 4, sizeof(codes));
  alignas(16) hip_bfloat16 values[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    int c = (codes >> (4 * d)) & 15;
    int m = c & 7;
    float mag = m < 4 ? m * .5f : m < 6 ? float(m - 2) : float(2 * m - 8);
    values[d] = hip_bfloat16((c & 8 ? -mag : mag) * scale);
  }
  __builtin_memcpy(dst + int64_t(i) * 512 + lane * 8, values, sizeof(values));
}
}  // namespace
