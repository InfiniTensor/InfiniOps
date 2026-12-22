#pragma once

#include <infini/ops/runtime.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace infini::ops::nvidia {
// A context mismatch is unsupported. Preserve CUDA failures as execution errors.
inline bool owns_stream(const Context &context) {
  if (context.device.type() != Device::Type::kNvidia || !context.stream) return false;
  int ordinal = -1;
  const auto status = cudaGetDevice(&ordinal);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  if (ordinal != context.device.index()) return false;
  CUcontext current = nullptr, owner = nullptr;
  const auto current_status = cuCtxGetCurrent(&current);
  if (current_status != CUDA_SUCCESS)
    throw std::runtime_error("cuCtxGetCurrent failed: " + std::to_string(current_status));
  if (!current) return false;
  const auto stream_status = cuStreamGetCtx(static_cast<CUstream>(context.stream), &owner);
  if (stream_status != CUDA_SUCCESS)
    throw std::runtime_error("cuStreamGetCtx failed: " + std::to_string(stream_status));
  return owner == current;
}
} // namespace infini::ops::nvidia
