#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::cpu {
struct GemmLayout {
  std::size_t batches, rows, cols, reduction;
  std::ptrdiff_t a_batch, b_batch, y_batch;
  std::ptrdiff_t a_row, a_reduction, b_reduction, b_col, y_row, y_col;
};

template <class Strides>
GemmLayout gemm_layout(std::size_t batches, std::size_t rows, std::size_t cols, std::size_t reduction,
                       const Strides &a, const Strides &b, const Strides &y,
                       bool transpose_a, bool transpose_b) {
  const auto a_row = a[a.size() - 2], a_col = a[a.size() - 1];
  const auto b_row = b[b.size() - 2], b_col = b[b.size() - 1];
  return {batches, rows, cols, reduction,
          a.size() > 2 ? a[a.size() - 3] : 0,
          b.size() > 2 ? b[b.size() - 3] : 0,
          y.size() > 2 ? y[y.size() - 3] : 0,
          transpose_a ? a_col : a_row, transpose_a ? a_row : a_col,
          transpose_b ? b_col : b_row, transpose_b ? b_row : b_col,
          y[y.size() - 2], y[y.size() - 1]};
}

INFINIOPS_INTERNAL void submit_gemm(const void *a, const void *b, void *y, DataType dtype,
                                    float alpha, const GemmLayout &layout);
} // namespace infini::ops::cpu
