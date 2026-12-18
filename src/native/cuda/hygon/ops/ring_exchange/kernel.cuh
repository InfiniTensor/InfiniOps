#pragma once
#include <cuda_runtime.h>

#include <cstdint>
namespace infini::ops::rolling_window {
template <bool Scatter, typename T>
__global__ void Transfer(const int* map, const T* src, T* dst, int ring_rows,
                         int width) {
  int row = blockIdx.x;
  int slot = map[row];
  bool active = slot >= 0 && slot < ring_rows;
  if (Scatter && !active) return;
  int64_t from = int64_t(Scatter ? row : slot) * width;
  int64_t to = int64_t(Scatter ? slot : row) * width;
  for (int64_t j = threadIdx.x; j < width; j += blockDim.x)
    dst[to + j] = active ? src[from + j] : T{};
}
}  // namespace infini::ops::rolling_window
