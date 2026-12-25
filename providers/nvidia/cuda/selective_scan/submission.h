#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>

namespace infini::ops::nvidia_selective_scan {

struct ScanLayout {
  std::size_t batch, length, channels, states;
  std::ptrdiff_t strides[10][3]{};
  bool contiguous;
};

using Buffers = std::array<const void *, 10>;

INFINIOPS_INTERNAL void submit(cudaStream_t stream, DataType data_dtype, DataType parameter_dtype,
                             const ScanLayout &layout, const Buffers &buffers);

} // namespace infini::ops::nvidia_selective_scan
