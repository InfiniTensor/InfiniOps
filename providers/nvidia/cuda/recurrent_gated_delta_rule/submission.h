#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>

namespace infini::ops::nvidia_recurrent_delta {

struct Layout {
  std::ptrdiff_t s[10][4]{};
  bool initial_i64, final_i64, norm, indexed;
  std::size_t pool, Hk, ratio;
};

using Views = std::array<const Tensor *, 10>;
using Buffers = std::array<const void *, 10>;

inline Layout make_layout(const Views &views, bool norm) {
  const auto *initial = views[6], *final = views[7];
  const auto key_heads = views[0]->size(2);
  Layout layout{{}, initial && initial->dtype() == DataType::kInt64,
                final && final->dtype() == DataType::kInt64, norm,
                initial != nullptr || final != nullptr, views[5]->size(0), key_heads,
                views[2]->size(2) / key_heads};
  for (std::size_t i = 0; i < views.size(); ++i)
    if (views[i])
      for (std::size_t dim = 0; dim < views[i]->ndim(); ++dim)
        layout.s[i][dim] = views[i]->stride(dim);
  return layout;
}

struct Geometry {
  std::size_t batch, value_heads, dimension;
  DataType data_dtype, gate_dtype;
};

INFINIOPS_INTERNAL void check_device(int device_index);
INFINIOPS_INTERNAL void submit(cudaStream_t stream, const Geometry &geometry, const Layout &layout,
                             const Buffers &buffers);
INFINIOPS_INTERNAL void submit_legacy(cudaStream_t stream, const Geometry &geometry,
                                    const Layout &layout, const Buffers &buffers);

} // namespace infini::ops::nvidia_recurrent_delta
