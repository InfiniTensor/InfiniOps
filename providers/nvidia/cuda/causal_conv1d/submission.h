#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>

namespace infini::ops::nvidia_causal_conv {

struct Layout {
  std::ptrdiff_t strides[9][3]{};
  std::size_t tokens, channels, pool;
  bool cu_i64, initial_i64, final_i64;
};

using Views = std::array<const Tensor *, 9>;
using Buffers = std::array<const void *, 9>;

inline Layout make_layout(const Views &views) {
  const auto is_i64 = [](const Tensor *tensor) {
    return tensor && tensor->dtype() == DataType::kInt64;
  };
  Layout layout{{}, views[0]->size(1), views[0]->size(2), views[2]->size(0),
                is_i64(views[4]), is_i64(views[5]), is_i64(views[6])};
  for (std::size_t i = 0; i < views.size(); ++i)
    if (views[i])
      for (std::size_t dim = 0; dim < views[i]->ndim(); ++dim)
        layout.strides[i][dim] = views[i]->stride(dim);
  return layout;
}

INFINIOPS_INTERNAL void check_device(int device_index);
INFINIOPS_INTERNAL void submit(cudaStream_t stream, DataType dtype, std::size_t requests,
                             const Layout &layout, const Buffers &buffers);

} // namespace infini::ops::nvidia_causal_conv
