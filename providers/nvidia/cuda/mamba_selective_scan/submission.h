#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>

namespace infini::ops::nvidia_mamba {

struct MambaScanLayout {
  std::size_t batch, length, channels, states;
  std::ptrdiff_t strides[10][3]{};
  bool contiguous;
};

using Buffers = std::array<const void *, 10>;

INFINIOPS_INTERNAL void submit(cudaStream_t stream, DataType data_dtype, DataType parameter_dtype,
                             const MambaScanLayout &layout, const Buffers &buffers);

} // namespace infini::ops::nvidia_mamba
