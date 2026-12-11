#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::cpu {
struct CastLayout {
  const std::size_t *shape;
  const std::ptrdiff_t *strides;
  bool contiguous;
};

INFINIOPS_INTERNAL void submit_cast(const void *input, void *output, DataType from, DataType to,
                                    std::size_t count, std::size_t rank, CastLayout in, CastLayout out);
} // namespace infini::ops::cpu
