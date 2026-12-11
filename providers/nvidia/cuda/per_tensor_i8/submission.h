#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include "../../../common/cuda_style/view_storage.h"

#include <cstdint>
#include <stdexcept>

namespace infini::ops::nvidia_per_tensor_i8_detail {

struct Layout {
  std::int64_t ndim = 0, shape[4]{}, x_stride[4]{}, packed_stride[4]{};
};

void Quantize(const void *, std::int8_t *, float *, DataType, Layout, std::size_t,
              bool, cudaStream_t);
void Dequantize(void *, const std::int8_t *, const float *, DataType, Layout,
                std::size_t, cudaStream_t);

// Preserve the fixed source's device, alignment, and storage qualification.
inline bool supports(const Tensor &x, const Tensor &packed, const Tensor &scale,
                     bool quant, bool is_static = true) {
  using cuda_style::nonoverlapping_output;
  using cuda_style::overlaps;
  using cuda_style::span_bytes;
  if ((x.dtype() != DataType::kFloat16 && x.dtype() != DataType::kFloat32 &&
       x.dtype() != DataType::kBFloat16) ||
      packed.dtype() != DataType::kInt8 ||
      scale.dtype() != DataType::kFloat32 || scale.numel() != 1 ||
      x.device().type() != Device::Type::kNvidia ||
      x.device() != packed.device() || x.device() != scale.device() ||
      x.shape() != packed.shape() || x.ndim() > 4 ||
      x.strides().size() != x.ndim() || packed.strides().size() != packed.ndim() ||
      !(quant ? nonoverlapping_output(packed) : nonoverlapping_output(x)) ||
      (quant && !is_static && !nonoverlapping_output(scale)))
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
  for (std::size_t axis = 0; axis < x.ndim(); ++axis)
    if (x.stride(axis) < 0 || packed.stride(axis) < 0 ||
        x.size(axis) > static_cast<std::size_t>(INT64_MAX))
      return false;
  std::size_t xb = 0, pb = 0, sb = 0;
  if (!span_bytes(x, xb) || !span_bytes(packed, pb) || !span_bytes(scale, sb) ||
      xb > INT64_MAX || pb > INT64_MAX || sb > INT64_MAX)
    return false;
  if ((xb && reinterpret_cast<std::uintptr_t>(x.data()) % x.element_size()) ||
      reinterpret_cast<std::uintptr_t>(scale.data()) % sizeof(float))
    return false;
  return !overlaps(x, xb, packed, pb) &&
         !(quant && !is_static && overlaps(x, xb, scale, sb)) &&
         !(quant ? overlaps(packed, pb, scale, sb) : overlaps(x, xb, scale, sb));
}

class Submission {
public:
  Submission(const Tensor &x, const Tensor &packed, const Tensor &scale,
             bool quant, bool is_static = true)
      : dtype_(x.dtype()), count_(x.numel()), device_(x.device()) {
    if (!supports(x, packed, scale, quant, is_static))
      throw std::invalid_argument("unsupported per-tensor INT8 operands");
    layout_.ndim = x.ndim();
    for (std::size_t axis = 0; axis < x.ndim(); ++axis) {
      layout_.shape[axis] = x.size(axis);
      layout_.x_stride[axis] = x.stride(axis);
      layout_.packed_stride[axis] = packed.stride(axis);
    }
  }

  void quantize(cudaStream_t stream, const Tensor &x, const Tensor &packed,
                const Tensor &scale, bool is_static) const {
    if (!supports(x, packed, scale, true, is_static) || !matches(x, packed))
      throw std::invalid_argument("unsupported per-tensor INT8 operands");
    Quantize(x.data(), static_cast<std::int8_t *>(const_cast<void *>(packed.data())),
             static_cast<float *>(const_cast<void *>(scale.data())), dtype_, layout_,
             count_, is_static, stream);
  }

  void dequantize(cudaStream_t stream, const Tensor &x, const Tensor &packed,
                  const Tensor &scale) const {
    if (!supports(x, packed, scale, false) || !matches(x, packed))
      throw std::invalid_argument("unsupported per-tensor INT8 operands");
    Dequantize(const_cast<void *>(x.data()), static_cast<const std::int8_t *>(packed.data()),
               static_cast<const float *>(scale.data()), dtype_, layout_, count_, stream);
  }

private:
  bool matches(const Tensor &x, const Tensor &packed) const {
    if (x.dtype() != dtype_ || x.device() != device_ ||
        x.ndim() != static_cast<std::size_t>(layout_.ndim))
      return false;
    for (std::size_t axis = 0; axis < x.ndim(); ++axis)
      if (x.size(axis) != static_cast<std::size_t>(layout_.shape[axis]) ||
          x.stride(axis) != layout_.x_stride[axis] ||
          packed.stride(axis) != layout_.packed_stride[axis])
        return false;
    return true;
  }

  DataType dtype_;
  Layout layout_{};
  std::size_t count_;
  Device device_;
};

} // namespace infini::ops::nvidia_per_tensor_i8_detail
