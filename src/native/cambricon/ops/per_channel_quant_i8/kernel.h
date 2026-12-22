#ifndef INFINI_OPS_CAMBRICON_PER_CHANNEL_QUANT_I8_KERNEL_H_
#define INFINI_OPS_CAMBRICON_PER_CHANNEL_QUANT_I8_KERNEL_H_

#include "base/per_channel_quant_i8.h"
#include "native/cambricon/common.h"

namespace infini::ops {
void CambriconPerChannelQuantI8Launch(cnrtQueue_t queue, int cores,
                                      int clusters, const Tensor& x,
                                      Tensor& packed, Tensor& scale);

template <>
class Operator<PerChannelQuantI8, Device::Type::kCambricon>
    : public PerChannelQuantI8 {
 public:
  static bool supports(const Tensor x, const Tensor packed,
                       const Tensor scale) {
    return x.device().type() == Device::Type::kCambricon &&
           x.device().index() >= 0 && x.ndim() == 2 && x.size(1) > 0 &&
           (x.dtype() == DataType::kBFloat16 ||
            x.dtype() == DataType::kFloat16 ||
            x.dtype() == DataType::kFloat32) &&
           x.IsContiguous() && packed.device() == x.device() &&
           scale.device() == x.device() && packed.shape() == x.shape() &&
           packed.dtype() == DataType::kInt8 && packed.IsContiguous() &&
           scale.shape() == Tensor::Shape{x.size(0), 1} &&
           scale.dtype() == DataType::kFloat32 && scale.IsContiguous();
  }

  Operator(const Tensor x, Tensor packed, Tensor scale)
      : PerChannelQuantI8(x, packed, scale), device_(x.device()) {
    CNRT_CHECK(cnrtDeviceGetAttribute(&cores_, cnrtAttrMcorePerCluster,
                                      device_.index()));
    CNRT_CHECK(cnrtDeviceGetAttribute(&clusters_, cnrtAttrClusterCount,
                                      device_.index()));
  }

  void operator()(const Tensor x, Tensor packed, Tensor scale) const override {
    if (x.device() != device_ || !supports(x, packed, scale))
      throw std::invalid_argument(
          "Invalid Cambricon per-channel INT8 quantization arguments");
    if (x.size(0) == 0) return;
    if (!x.data() || !packed.data() || !scale.data())
      throw std::invalid_argument(
          "Missing Cambricon per-channel INT8 quantization storage");
    CambriconPerChannelQuantI8Launch(static_cast<cnrtQueue_t>(stream_), cores_,
                                     clusters_, x, packed, scale);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};
}  // namespace infini::ops
#endif
