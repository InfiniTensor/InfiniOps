#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon {
struct ColumnSum {
  int rows, cols;

  static bool supports(int rows, int cols) {
    return (rows == 1025 && cols == 1024) || (rows == 4096 && cols == 1152) ||
           (rows >= 256 && rows <= 480 && (cols == 2560 || cols == 4096));
  }
};

void launch_column_sum(cnrtQueue_t queue, const void *input, void *output, void *scratch,
                       ColumnSum shape);
void launch_transposed_sum(cnrtQueue_t queue, const void *input, void *output);
#ifdef INFINIOPS_CAMBRICON_STRIDED_REDUCE
void launch_strided_bias(cnrtQueue_t queue, const void *input, void *output, int cols, int pitch);
#endif
} // namespace infini::ops::cambricon
