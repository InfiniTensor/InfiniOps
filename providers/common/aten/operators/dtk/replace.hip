#include "replace.h"
#include <hip/hip_runtime.h>
#include <c10/hip/HIPStream.h>
#include "../gpu/bfloat16.h"
#include <stdexcept>

namespace infini::ops::aten_ops::dtk {
namespace {
struct alignas(16) Pack {
  gpu::Bits x[8];
};
constexpr int pitch = 4096 / 8;

// One wave owns 512 columns. Every lane sees the same match masks and
// walks them in token order, including the first add to positive zero.
__global__ void split_rows(const int64_t *ids, const int *pos, int images, const Pack *dy,
                           Pack *table, Pack *updates, int rows, int64_t padding, float scale) {
  const int row = blockIdx.y, lane = threadIdx.x, col = blockIdx.x * 64 + lane;
  __shared__ int image[512];
  for (int i = lane; i < rows; i += 64) image[i] = -1;
  __syncthreads();
  for (int i = lane; i < images; i += 64) image[pos[i]] = i;
  __syncthreads();
  const int dst = image[row];
  if (dst >= 0) {
    if (updates) updates[dst * pitch + col] = dy[row * pitch + col];
    return;
  }
  const int64_t key = ids[row];
  if (key == padding) return;

  float sum[8] = {};
  for (int base = 0; base < rows; base += 64) {
    const int i = base + lane;
    const bool match = i < rows && image[i] < 0 && ids[i] == key;
    auto mask = __ballot(match);
    while (mask) {
      const int j = base + __ffsll(mask) - 1;
      if (j < row) return; // Only the first text occurrence writes.
      const Pack g = dy[j * pitch + col];
#pragma unroll
      for (int k = 0; k < 8; ++k) sum[k] += gpu::widen(g.x[k]);
      mask &= mask - 1;
    }
  }
  Pack out;
#pragma unroll
  for (int k = 0; k < 8; ++k) out.x[k] = gpu::narrow(sum[k] * scale);
  table[key * pitch + col] = out;
}

__global__ void gather_rows(const int *pos, const Pack *dy, Pack *updates) {
  const int col = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
  updates[row * pitch + col] = dy[pos[row] * pitch + col];
}

// Sorted groups have exactly one nonzero contribution after FP32 reduction.
// The caller rounds each group and adds the destination's initial +0.
__global__ void write_groups(const int64_t *keys, const int64_t *group, const Pack *rounded,
                             Pack *table) {
  const int row = blockIdx.y, col = blockIdx.x * 256 + threadIdx.x;
  const int64_t key = keys[row];
  if (row && keys[row - 1] == key) return;
  table[key * pitch + col] = rounded[group[row] * pitch + col];
}
} // namespace

void replace_backward(const int64_t *ids, const int *pos, int images, const void *dy,
                      void *table, void *updates, int rows, int64_t padding, float scale) {
  auto stream = c10::hip::getCurrentHIPStream().stream();
  auto src = static_cast<const Pack *>(dy);
  auto dst = static_cast<Pack *>(updates);
  if (!dst && images == rows) return; // No text IDs, table already cleared.
  if (table && images != rows)
    split_rows<<<dim3(8, rows), 64, 0, stream>>>(ids, pos, images, src,
        static_cast<Pack *>(table), dst, rows, padding, scale);
  else if (dst)
    gather_rows<<<dim3(2, images), 256, 0, stream>>>(pos, src, dst);
  auto status = hipGetLastError();
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

void scatter_groups(const int64_t *keys, const int64_t *group, const void *rounded,
                    void *table, int rows) {
  auto stream = c10::hip::getCurrentHIPStream().stream();
  write_groups<<<dim3(2, rows), 256, 0, stream>>>(keys, group,
      static_cast<const Pack *>(rounded), static_cast<Pack *>(table));
  auto status = hipGetLastError();
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
} // namespace infini::ops::aten_ops::dtk
