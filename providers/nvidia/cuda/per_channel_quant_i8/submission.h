#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include "../../../common/cuda_style/view_storage.h"

#include <cstdint>
#include <stdexcept>

namespace infini::ops::nvidia_per_channel_i8_detail {

void Launch(const void *, std::int8_t *, float *, DataType, std::size_t,
            std::size_t, cudaStream_t);

inline bool supports(const Tensor &x, const Tensor &packed, const Tensor &scale) {
  using cuda_style::overlaps;
  using cuda_style::span_bytes;
  if (x.device().type() != Device::Type::kNvidia ||
      x.device() != packed.device() || x.device() != scale.device() ||
      x.ndim() != 2 || x.shape() != packed.shape() || !x.IsContiguous() ||
      !packed.IsContiguous() || !scale.IsContiguous() ||
      scale.shape() != Tensor::Shape{x.size(0), 1} ||
      packed.dtype() != DataType::kInt8 || scale.dtype() != DataType::kFloat32 ||
      (x.dtype() != DataType::kFloat16 && x.dtype() != DataType::kBFloat16 &&
       x.dtype() != DataType::kFloat32) ||
      !x.size(1))
    return false;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess || device != x.device().index())
    return false;
  if (x.dtype() == DataType::kBFloat16) {
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        major < 8)
      return false;
  }
  std::size_t xb = 0, pb = 0, sb = 0;
  if (!span_bytes(x, xb) || !span_bytes(packed, pb) || !span_bytes(scale, sb))
    return false;
  if ((xb && reinterpret_cast<std::uintptr_t>(x.data()) % x.element_size()) ||
      (sb && reinterpret_cast<std::uintptr_t>(scale.data()) % sizeof(float)))
    return false;
  return !overlaps(x, xb, packed, pb) && !overlaps(x, xb, scale, sb) &&
         !overlaps(packed, pb, scale, sb);
}

inline void submit(cudaStream_t stream, const Tensor &x, const Tensor &packed, const Tensor &scale) {
  if (!supports(x, packed, scale))
    throw std::invalid_argument("unsupported per-channel INT8 operands");
  Launch(x.data(), static_cast<std::int8_t *>(const_cast<void *>(packed.data())),
         static_cast<float *>(const_cast<void *>(scale.data())), x.dtype(),
         x.size(0), x.size(1), stream);
}

} // namespace infini::ops::nvidia_per_channel_i8_detail
