#ifndef INFINI_OPS_MOORE_PER_CHANNEL_QUANT_I8_KERNEL_H_
#define INFINI_OPS_MOORE_PER_CHANNEL_QUANT_I8_KERNEL_H_

#include "base/per_channel_quant_i8.h"
#include "native/cuda/moore/runtime_.h"

namespace infini::ops::moore_per_channel_i8_detail {
void Launch(const void* input, int8_t* packed, float* scale, DataType dtype,
            size_t rows, size_t columns, musaStream_t stream);
}

namespace infini::ops {
template <>
class Operator<PerChannelQuantI8, Device::Type::kMoore>
    : public PerChannelQuantI8 {
 public:
  using PerChannelQuantI8::PerChannelQuantI8;
  static bool supports(const Tensor x, Tensor packed, Tensor scale) {
    return x.device().type() == Device::Type::kMoore &&
           x.device() == packed.device() && x.device() == scale.device() &&
           x.ndim() == 2 && x.shape() == packed.shape() && x.IsContiguous() &&
           packed.IsContiguous() && scale.IsContiguous() &&
           scale.shape() == Tensor::Shape{x.size(0), 1} && x.size(1) > 0 &&
           x.size(1) % 8 == 0 && packed.dtype() == DataType::kInt8 &&
           scale.dtype() == DataType::kFloat32 &&
           (x.dtype() == DataType::kFloat16 ||
            x.dtype() == DataType::kBFloat16 ||
            x.dtype() == DataType::kFloat32);
  }
  bool capture_safe() const override { return true; }
  void operator()(const Tensor x, Tensor packed, Tensor scale) const override {
    moore_per_channel_i8_detail::Launch(
        x.data(), static_cast<int8_t*>(packed.data()),
        static_cast<float*>(scale.data()), x.dtype(), x.size(0), x.size(1),
        static_cast<musaStream_t>(stream_));
  }
};
}  // namespace infini::ops
#endif
