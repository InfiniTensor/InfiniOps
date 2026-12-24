#pragma once

#include <cnrt.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops {
template <typename T>
void FillUnion(void *workspace, cnrtQueue_t queue, int core_per_cluster,
               int cluster_count, const T *device_value, double host_value,
               T *out, const std::size_t *shape, const std::ptrdiff_t *strides,
               std::size_t elements, int rank, bool contiguous);

void FillHost64(void *workspace, cnrtQueue_t queue, cnrtDim3_t grid,
                std::uint64_t value, void *out, const std::size_t *shape,
                const std::ptrdiff_t *strides, std::size_t elements, int rank,
                bool contiguous);

void FillRaw64Union(void *workspace, cnrtQueue_t queue, int core_per_cluster,
                    int cluster_count, const void *device_value, void *out,
                    const std::size_t *shape, const std::ptrdiff_t *strides,
                    std::size_t elements, int rank, bool contiguous);
} // namespace infini::ops
