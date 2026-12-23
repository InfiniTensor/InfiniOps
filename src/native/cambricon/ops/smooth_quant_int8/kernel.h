#ifndef INFINI_OPS_CAMBRICON_SMOOTH_QUANT_INT8_KERNEL_H_
#define INFINI_OPS_CAMBRICON_SMOOTH_QUANT_INT8_KERNEL_H_

#include <climits>
#include <cmath>

#include "base/smooth_quant_int8.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconSmoothQuantInt8Launch(cnrtQueue_t queue, int cores, int clusters,
                                    const Tensor& input,
                                    const std::optional<Tensor>& smooth,
                                    const std::optional<Tensor>& offsets,
                                    const std::optional<double>& swiglu_limit,
                                    const std::optional<Tensor>& row_weights,
                                    Tensor& packed, Tensor& scales);

template <>
class Operator<SmoothQuantInt8, Device::Type::kCambricon>
    : public SmoothQuantInt8 {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, const std::optional<Tensor> smooth,
                       const std::optional<Tensor> offsets,
                       const std::optional<double> swiglu_limit,
                       const std::optional<Tensor> row_weights, Tensor packed,
                       Tensor scales) {
    if (input.device().type() != Device::Type::kCambricon ||
        input.device().index() < 0 || input.ndim() != 2 || packed.ndim() != 2 ||
        input.numel() == 0 || input.size(0) > INT_MAX ||
        input.dtype() != DataType::kBFloat16 ||
        packed.dtype() != DataType::kInt8 ||
        scales.dtype() != DataType::kFloat32)
      return false;
    if (smooth &&
        (smooth->ndim() != 2 || smooth->size(0) == 0 || smooth->size(0) > 256 ||
         smooth->device() != input.device() || !smooth->IsContiguous() ||
         smooth->dtype() != DataType::kBFloat16))
      return false;
    for (const auto& x : {input, packed, scales})
      if (x.device() != input.device() || !x.IsContiguous()) return false;
    const auto width =
        smooth ? smooth->size(1) : input.size(1) / (swiglu_limit ? 2 : 1);
    const auto rows = input.size(0);
    if (width < (swiglu_limit ? 128 : 256) ||
        width > (swiglu_limit ? 2048 : 4096) || (width & (width - 1)) != 0 ||
        input.size(1) != (swiglu_limit ? 2 * width : width) ||
        packed.shape() != Tensor::Shape{rows, width} || scales.numel() != rows)
      return false;
    if (offsets) {
      if (offsets->device() != input.device() || offsets->ndim() != 1 ||
          offsets->size(0) < 2 || offsets->size(0) > 257 ||
          (smooth && offsets->size(0) != smooth->size(0) + 1) ||
          offsets->dtype() != DataType::kInt32 || !offsets->IsContiguous())
        return false;
    } else if (smooth && smooth->size(0) != 1) {
      return false;
    }
    return (!swiglu_limit ||
            (std::isfinite(*swiglu_limit) && *swiglu_limit >= 0)) &&
           (!row_weights ||
            (swiglu_limit && row_weights->device() == input.device() &&
             row_weights->dtype() == DataType::kBFloat16 &&
             row_weights->numel() == rows && row_weights->IsContiguous()));
  }

  Operator(const Tensor input, const std::optional<Tensor> smooth,
           const std::optional<Tensor> offsets,
           const std::optional<double> swiglu_limit,
           const std::optional<Tensor> row_weights, Tensor packed,
           Tensor scales)
      : SmoothQuantInt8(input, smooth, offsets, swiglu_limit, row_weights,
                        packed, scales),
        device_(input.device()) {
    CNRT_CHECK(cnrtDeviceGetAttribute(&cores_, cnrtAttrMcorePerCluster,
                                      device_.index()));
    CNRT_CHECK(cnrtDeviceGetAttribute(&clusters_, cnrtAttrClusterCount,
                                      device_.index()));
  }
  void operator()(const Tensor input, const std::optional<Tensor> smooth,
                  const std::optional<Tensor> offsets,
                  const std::optional<double> swiglu_limit,
                  const std::optional<Tensor> row_weights, Tensor packed,
                  Tensor scales) const override {
    if (input.device() != device_ ||
        !supports(input, smooth, offsets, swiglu_limit, row_weights, packed,
                  scales) ||
        !input.data() || (smooth && !smooth->data()) || !packed.data() ||
        !scales.data() || (offsets && !offsets->data()) ||
        (row_weights && !row_weights->data()))
      throw std::invalid_argument(
          "Invalid Cambricon DeepSeek V4 SmoothQuant arguments");
    CambriconSmoothQuantInt8Launch(static_cast<cnrtQueue_t>(stream_), cores_,
                                   clusters_, input, smooth, offsets,
                                   swiglu_limit, row_weights, packed, scales);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};
}  // namespace infini::ops
#endif
