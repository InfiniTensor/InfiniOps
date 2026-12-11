#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <limits>

namespace infini::ops::nvidia_delta_gating {

inline constexpr unsigned int block_size = 256;

inline bool supports_grid(std::size_t total) {
  return total / block_size + (total % block_size != 0) <=
         std::numeric_limits<unsigned int>::max();
}

struct Layout {
  std::ptrdiff_t strides[6][3]{};
  std::size_t total, seq, hidden;
  float beta, threshold;
};

inline Layout make_layout(const std::array<Tensor, 6> &tensors, float beta, float threshold) {
  const auto &a = tensors[1];
  Layout layout{{}, a.numel(), a.size(1), a.size(2), beta, threshold};
  for (std::size_t i = 0; i < tensors.size(); ++i)
    for (std::size_t dim = 0; dim < tensors[i].ndim(); ++dim)
      layout.strides[i][dim] = tensors[i].stride(dim);
  return layout;
}

INFINIOPS_INTERNAL void check_device(int device_index);
INFINIOPS_INTERNAL void submit(cudaStream_t stream, DataType dtype, const Layout &layout,
                             const void *a_log, const void *a, const void *b, const void *dt_bias,
                             float *g, float *beta_output);

} // namespace infini::ops::nvidia_delta_gating
