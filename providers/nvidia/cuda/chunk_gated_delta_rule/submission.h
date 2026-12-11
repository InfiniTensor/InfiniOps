#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <limits>

namespace infini::ops::nvidia_chunk_delta {

struct Layout {
  // q, k, v, g, beta, initial state, boundaries, read slots, write slots, output, final state.
  std::ptrdiff_t s[11][4]{};
  bool cu_i64, initial_i64, final_i64, norm, indexed, packed;
  std::size_t T, pool, Hk, ratio;
};

using Views = std::array<const Tensor *, 11>;
using Buffers = std::array<const void *, 11>;

inline Layout make_layout(const Views &views, bool norm) {
  const auto is_i64 = [](const Tensor *tensor) {
    return tensor && tensor->dtype() == DataType::kInt64;
  };
  const auto heads = views[0]->size(2);
  Layout layout{{}, is_i64(views[6]), is_i64(views[7]), is_i64(views[8]),
                norm, views[7] != nullptr || views[8] != nullptr, views[6] != nullptr,
                views[0]->size(1), views[5]->size(0), heads, views[2]->size(2) / heads};
  for (std::size_t i = 0; i < views.size(); ++i)
    if (views[i])
      for (std::size_t dim = 0; dim < views[i]->ndim(); ++dim)
        layout.s[i][dim] = views[i]->stride(dim);
  return layout;
}

struct Geometry {
  std::size_t requests, value_heads, dimension;
  DataType data_dtype, gate_dtype;
};

// The caller has already checked D64/D128 and a nonzero value-head count.
inline const char *workspace_size(const Geometry &geometry, std::size_t &bytes) {
  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  const auto per_head = geometry.dimension * geometry.dimension * sizeof(float);
  if (geometry.requests > maximum / geometry.value_heads ||
      geometry.requests * geometry.value_heads > maximum / per_head)
    return "chunk delta workspace size overflows";
  bytes = geometry.requests * geometry.value_heads * per_head;
  if (bytes / sizeof(float) > std::size_t(std::numeric_limits<std::ptrdiff_t>::max()))
    return "chunk delta workspace element offset exceeds ptrdiff";
  return nullptr;
}

INFINIOPS_INTERNAL void check_device(int device_index);
INFINIOPS_INTERNAL void submit(cudaStream_t stream, float *workspace, const Geometry &geometry,
                             const Layout &layout, const Buffers &buffers);

} // namespace infini::ops::nvidia_chunk_delta
