#pragma once
#include "active_stream.h"

namespace infini::ops::nvidia {
inline bool owns_direct_stream(const Context &ctx) {
  if (ctx.stream) return owns_stream(ctx);
  int device = -1;
  const auto status = cudaGetDevice(&device);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  return ctx.device.type() == Device::Type::kNvidia && device == ctx.device.index();
}
} // namespace infini::ops::nvidia
