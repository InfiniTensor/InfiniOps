#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::nvidia_moe_gate {

inline bool supports_groups(std::size_t groups, std::size_t experts) {
  return groups && groups <= 32 && !(groups & (groups - 1)) && experts / groups <= 32;
}

struct Geometry {
  std::size_t tokens, experts, topk, groups, selected_groups, shared;
  float scale;
  bool apply_scale;
  DataType dtype;
};

INFINIOPS_INTERNAL void submit(cudaStream_t stream, const Geometry &geometry,
                             const void *input, const float *bias, float *weights,
                             std::int32_t *indices);

} // namespace infini::ops::nvidia_moe_gate
