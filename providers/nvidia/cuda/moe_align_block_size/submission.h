#pragma once

#include <infini/ops/export.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::nvidia_moe_alignment {

struct Geometry {
  int device_index;
  std::size_t numel, sorted_capacity, expert_capacity;
  std::int32_t num_experts, block_size;
};

INFINIOPS_INTERNAL void submit(cudaStream_t stream, const Geometry &geometry,
                             const std::int32_t *ids, const std::int32_t *map, std::int32_t map_size,
                             std::int32_t *sorted_ids, std::int32_t *experts, std::int32_t *count);

} // namespace infini::ops::nvidia_moe_alignment
