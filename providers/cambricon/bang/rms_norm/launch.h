#pragma once

#include <cnrt.h>
#include <cstddef>

namespace infini::ops {

template <class T, class Weight>
void RmsNormUnion(void *workspace, int core_per_cluster, int cluster_count,
                  cnrtQueue_t queue, void *out, const void *input, const void *weight,
                  const std::size_t *shape, const std::ptrdiff_t *out_strides,
                  const std::ptrdiff_t *input_strides, float eps, int rank);

} // namespace infini::ops
