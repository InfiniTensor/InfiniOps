#pragma once

#include <cnrt.h>

namespace infini::ops::cambricon {
// Sizes and strides in bytes, except the row and group counts.
struct CopyTiles {
  int groups, rows, width;
  int input_group, input_row, output_group, output_row;
};

void copy_tiles(CopyTiles tiles, const void *input, void *output, cnrtQueue_t queue);
} // namespace infini::ops::cambricon
