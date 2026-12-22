#ifndef INFINI_OPS_CAMBRICON_MHC_RMS_SCALE_KERNEL_H_
#define INFINI_OPS_CAMBRICON_MHC_RMS_SCALE_KERNEL_H_

#include <cmath>

#include "base/mhc_rms_scale.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconMhcRmsScaleLaunch(cnrtQueue_t queue, int cores, int clusters,
                                const Tensor& x, const Tensor& mixes,
                                double epsilon, Tensor& out);

template <>
class Operator<MhcRmsScale, Device::Type::kCambricon> : public MhcRmsScale {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor x, const Tensor mixes, double epsilon,
                       Tensor out) {
    if (x.device().type() != Device::Type::kCambricon || x.device().index() < 0)
      return false;
    for (const auto& t : {x, mixes, out})
      if (t.device() != x.device() || !t.IsContiguous()) return false;

    if (x.ndim() != 4 || x.numel() == 0 || mixes.ndim() != 3 ||
        out.shape() != mixes.shape() || mixes.size(0) != x.size(0) ||
        mixes.size(1) != x.size(1) || mixes.size(2) == 0 ||
        mixes.size(2) > 64 || !std::isfinite(epsilon) || epsilon <= 0.0)
      return false;
    const auto dim = x.size(2) * x.size(3);
    return dim >= 128 && dim <= 16384 && (dim & (dim - 1)) == 0 &&
           x.dtype() == DataType::kBFloat16 && mixes.dtype() == x.dtype() &&
           out.dtype() == x.dtype();
  }

  Operator(const Tensor x, const Tensor mixes, double epsilon, Tensor out)
      : MhcRmsScale(x, mixes, epsilon, out), device_(x.device()) {
    CNRT_CHECK(cnrtDeviceGetAttribute(&cores_, cnrtAttrMcorePerCluster,
                                      device_.index()));
    CNRT_CHECK(cnrtDeviceGetAttribute(&clusters_, cnrtAttrClusterCount,
                                      device_.index()));
  }
  void operator()(const Tensor x, const Tensor mixes, double epsilon,
                  Tensor out) const override {
    if (x.device() != device_ || !supports(x, mixes, epsilon, out))
      throw std::invalid_argument("Invalid Cambricon MhcRmsScale arguments");
    for (const auto& t : {x, mixes, out})
      if (!t.data())
        throw std::invalid_argument("Missing Cambricon MhcRmsScale storage");
    CambriconMhcRmsScaleLaunch(static_cast<cnrtQueue_t>(stream_), cores_,
                               clusters_, x, mixes, epsilon, out);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};
}  // namespace infini::ops
#endif
