#pragma once
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
namespace infini::ops::rolling_window {
// One block per history or query row. Finish all map generation before any
// layer mutates its ring. The sorted live runs cover the first T_live rows.
static __global__ void Expand(const int* runs, int groups, int rows, int width,
                              int capacity, int* indices, int* history,
                              int* commits, int* slots, int* positions) {
  const int b = blockIdx.x;
  const bool old = b < groups;
  const int row = b - groups;
  int g = b;
  if (!old) {
    int lo = 0, hi = groups;
    while (lo < hi) {
      const int mid = lo + (hi - lo) / 2;
      const int* run = runs + int64_t(mid) * 5;
      if (run[2] > 0 && int64_t(run[3]) + run[2] <= row)
        lo = mid + 1;
      else
        hi = mid;
    }
    g = lo;
  }
  const int* r = runs + int64_t(g) * 5;
  const bool valid = g < groups && r[0] >= 0 && r[0] < INT_MAX / capacity &&
                     r[2] > 0 && r[3] >= 0 && r[2] <= rows - r[3] &&
                     r[4] >= 0 && r[1] >= r[4] && r[1] <= INT_MAX - r[2];
  if (old) {
    for (int64_t j = threadIdx.x; j < width; j += blockDim.x) {
      int pos = r[1] - width + j;
      history[g * width + j] =
          (valid && pos >= r[4]) ? r[0] * capacity + pos % capacity : -1;
    }
    return;
  }
  const bool live = valid && row >= r[3];
  const int pos = live ? r[1] + (row - r[3]) : 0;
  if (!threadIdx.x) {
    slots[row] = live ? r[0] : -1;
    positions[row] = pos;
    commits[row] = (live && r[2] - (row - r[3]) <= capacity)
                       ? r[0] * capacity + pos % capacity
                       : -1;
  }
  for (int64_t j = threadIdx.x; j < width; j += blockDim.x) {
    int id = -1;
    if (live && pos - j >= r[4]) {
      const int src = row - j;
      id = src >= r[3] ? groups * width + src : (g + 1) * width + (src - r[3]);
    }
    indices[int64_t(row) * width + j] = id;
  }
}
}  // namespace infini::ops::rolling_window
