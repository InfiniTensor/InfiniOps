#pragma once

#include "base/per_channel_quant_i8.h"
#include "native/cuda/ops/binary_view.h"

namespace infini::ops {

template <typename Backend>
class CudaPerChannelQuantI8 : public PerChannelQuantI8 {
 public:
  using PerChannelQuantI8::PerChannelQuantI8;
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor x, Tensor packed, Tensor scale) {
    using namespace cuda_binary_view;
    if (x.device().type() != Backend::kDeviceType ||
        x.device() != packed.device() || x.device() != scale.device() ||
        x.ndim() != 2 || x.shape() != packed.shape() || !x.IsContiguous() ||
        !packed.IsContiguous() || !scale.IsContiguous() ||
        scale.shape() != Tensor::Shape{x.shape()[0], 1} ||
        packed.dtype() != DataType::kInt8 ||
        scale.dtype() != DataType::kFloat32 ||
        (x.dtype() != DataType::kFloat16 && x.dtype() != DataType::kBFloat16 &&
         x.dtype() != DataType::kFloat32) ||
        !x.shape()[1])
      return false;
    int device = -1;
    if (Backend::GetDevice(&device) != Backend::kSuccess ||
        device != x.device().index())
      return false;
    std::size_t xb = 0, pb = 0, sb = 0;
    if (!SpanBytes(x, &xb) || !SpanBytes(packed, &pb) || !SpanBytes(scale, &sb))
      return false;
    if ((xb && reinterpret_cast<std::uintptr_t>(x.data()) % x.element_size()) ||
        (sb && reinterpret_cast<std::uintptr_t>(scale.data()) % sizeof(float)))
      return false;
    return !Overlaps(x, xb, packed, pb) && !Overlaps(x, xb, scale, sb) &&
           !Overlaps(packed, pb, scale, sb);
  }
};

}  // namespace infini::ops
