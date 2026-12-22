#pragma once
#include <cnrt.h>
#include <cstddef>

namespace infini::ops::cambricon {
void submit_pairs(cnrtQueue_t stream, const void *input, const void *rows, const void *columns,
                  void *out, void *status, std::size_t m, std::size_t n, std::size_t count, bool put);
} // namespace infini::ops::cambricon
