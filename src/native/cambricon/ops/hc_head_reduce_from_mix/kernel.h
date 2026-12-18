#ifndef INFINI_OPS_CAMBRICON_HC_HEAD_REDUCE_FROM_MIX_KERNEL_H_
#define INFINI_OPS_CAMBRICON_HC_HEAD_REDUCE_FROM_MIX_KERNEL_H_

#include <cmath>

#include "base/hc_head_reduce_from_mix.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconHcHeadReduceFromMixLaunch(cnrtQueue_t queue, int cores,
                                        int clusters, const Tensor& x,
                                        const Tensor& mixes, const Tensor& base,
                                        const Tensor& scale, double epsilon,
                                        Tensor& out);

template <>
class Operator<HcHeadReduceFromMix, Device::Type::kCambricon>
    : public HcHeadReduceFromMix {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor x, const Tensor mixes, const Tensor base,
                       const Tensor scale, double epsilon, const Tensor out) {
    const auto is_activation = [](DataType type) {
      return type == DataType::kBFloat16 || type == DataType::kFloat16 ||
             type == DataType::kFloat32;
    };
    if (x.device().type() != Device::Type::kCambricon ||
        x.device().index() < 0 || x.ndim() != 4 || x.numel() == 0 ||
        mixes.ndim() != 3 || out.ndim() != 3 || base.ndim() != 1 ||
        scale.ndim() != 1 || !is_activation(x.dtype()) ||
        !is_activation(mixes.dtype()) || out.dtype() != x.dtype() ||
        base.dtype() != DataType::kFloat32 ||
        scale.dtype() != DataType::kFloat32 || !std::isfinite(epsilon) ||
        epsilon < 0 || !std::isfinite(static_cast<float>(epsilon)))
      return false;
    for (const auto& tensor : {x, mixes, base, scale, out})
      if (tensor.device() != x.device() || !tensor.IsContiguous()) return false;
    const size_t hc = x.size(2);
    const size_t hidden = x.size(3);
    return hc <= 32 && hidden >= hc && hidden <= 16384 &&
           mixes.shape() == Tensor::Shape{x.size(0), x.size(1), hc} &&
           out.shape() == Tensor::Shape{x.size(0), x.size(1), hidden} &&
           base.size(0) == hc && scale.size(0) == 1;
  }

  Operator(const Tensor x, const Tensor mixes, const Tensor base,
           const Tensor scale, double epsilon, Tensor out)
      : HcHeadReduceFromMix(x, mixes, base, scale, epsilon, out),
        device_(x.device()) {
    CNRT_CHECK(cnrtDeviceGetAttribute(&cores_, cnrtAttrMcorePerCluster,
                                      device_.index()));
    CNRT_CHECK(cnrtDeviceGetAttribute(&clusters_, cnrtAttrClusterCount,
                                      device_.index()));
  }

  void operator()(const Tensor x, const Tensor mixes, const Tensor base,
                  const Tensor scale, double epsilon,
                  Tensor out) const override {
    if (x.device() != device_ ||
        !supports(x, mixes, base, scale, epsilon, out) || !x.data() ||
        !mixes.data() || !base.data() || !scale.data() || !out.data())
      throw std::invalid_argument(
          "Invalid Cambricon DeepSeek V4 MHC head arguments");
    CambriconHcHeadReduceFromMixLaunch(static_cast<cnrtQueue_t>(stream_),
                                       cores_, clusters_, x, mixes, base, scale,
                                       epsilon, out);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
#endif
