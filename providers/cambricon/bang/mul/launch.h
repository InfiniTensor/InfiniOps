#pragma once

#include <cnrt.h>
#include <cstddef>

namespace infini::ops {

template <class T>
void MulUnion(void *workspace, cnrtQueue_t queue, int core_per_cluster,
              int cluster_count, const T *input, const T *other, T *out,
              const std::size_t *out_shape, const std::ptrdiff_t *input_strides,
              const std::ptrdiff_t *other_strides, const std::ptrdiff_t *out_strides,
              std::size_t elements, int rank, bool fast_path, bool out_contiguous);

} // namespace infini::ops
