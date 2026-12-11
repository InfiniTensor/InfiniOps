#pragma once

#include <cnrt.h>
#include <infini/rt.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops {
using infini::rt::DataType;

namespace embedding_detail {
constexpr std::size_t VisitedOffset(std::size_t rank) {
  const auto bytes = rank * sizeof(std::size_t) +
                     rank * sizeof(std::ptrdiff_t) +
                     (rank + 1) * sizeof(std::ptrdiff_t);
  constexpr auto alignment = alignof(std::int32_t);
  return (bytes + alignment - 1) / alignment * alignment;
}
} // namespace embedding_detail

void EmbeddingKernelLaunch(
    void *workspace, DataType input_dtype, DataType weight_dtype,
    int core_per_cluster, int cluster_count, cnrtQueue_t queue, void *output,
    const void *input, void *weight, std::size_t num_indices,
    std::size_t input_ndim, const std::size_t *input_shape,
    const std::ptrdiff_t *input_strides, const std::ptrdiff_t *output_strides,
    std::ptrdiff_t weight_row_stride, std::ptrdiff_t weight_col_stride,
    std::size_t embedding_dim, std::size_t vocab_size, bool apply_max_norm,
    float max_norm, float norm_type, bool launch_custom_forward);
} // namespace infini::ops
