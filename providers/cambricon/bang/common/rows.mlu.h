#pragma once
#include "rows.h"
#include <stdexcept>

namespace infini::ops::cambricon {

inline void check_row_launch() {
  if (const auto status = cnrtGetLastError(); status != cnrtSuccess)
    throw std::runtime_error(cnrtGetErrorStr(status));
}

// One task owns an entire row segment. A tile is bounded independently of
// the user pitch. Each operation reuses its own pinned NRAM and math routine.
template <class T, class Operation>
__mlu_global__ void map_rows(Rows rows, T *out, Operation op) {
  constexpr auto capacity = Operation::capacity;
  const auto tiles = 1 + (rows.width - 1) / capacity;
  const auto total = tiles * rows.count;
  for (std::size_t tile = taskId; tile < total; tile += taskDim) {
    const auto row = tile / tiles;
    const auto col = (tile % tiles) * capacity;
    const auto n = rows.width - col < capacity ? rows.width - col : capacity;
    T *result = op(rows, row, col, n);
    __memcpy(out + row * rows.out + col, result, n * sizeof(T), NRAM2GDRAM);
  }
}

template <class T, class Operation>
void launch_rows(cnrtQueue_t queue, cnrtDim3_t grid, Rows rows, T *out, Operation op) {
  if (!rows.count || !rows.width) return;
  check_row_launch();
  map_rows<T, Operation><<<grid, cnrtFuncTypeUnion1, queue>>>(rows, out, op);
  check_row_launch();
}
} // namespace infini::ops::cambricon
