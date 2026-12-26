#pragma once

#include <cnrt.h>

namespace infini::ops::cambricon {
struct Product {
  enum Mode { mixed, scale } mode;
  static constexpr int width = 128;
  int heads, rows;
};

void multiply_tiles(cnrtQueue_t queue, Product product, bool bf16,
                    const void *lhs, const void *rhs, void *out);
} // namespace infini::ops::cambricon
