#pragma once
#include <cstdint>
namespace infini::ops::paged_index {
__device__ inline int Physical(const int* pages, int groups, int cols, int size,
                               int pool, int group, int length,
                               int64_t position) {
  if (group < 0 || group >= groups || position < 0 || position >= length ||
      position / size >= cols)
    return -1;
  const int page = pages[int64_t(group) * cols + position / size];
  const auto row = int64_t(page) * size + position % size;
  return row >= 0 && row < pool ? int(row) : -1;
}
}  // namespace infini::ops::paged_index
