#pragma once

#include <cnrt.h>
#include <cstddef>

namespace infini::ops {

template <class T>
void FusedAddRmsNormUnion(int core_per_cluster, int cluster_count,
                          cnrtQueue_t queue, void *input, void *residual,
                          const void *weight, std::size_t rows, std::size_t width,
                          std::ptrdiff_t input_row_stride,
                          std::ptrdiff_t residual_row_stride, float epsilon);

} // namespace infini::ops
