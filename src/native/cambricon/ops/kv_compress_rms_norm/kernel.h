#ifndef INFINI_OPS_CAMBRICON_KV_COMPRESS_RMS_NORM_KERNEL_H_
#define INFINI_OPS_CAMBRICON_KV_COMPRESS_RMS_NORM_KERNEL_H_

#include <cmath>

#include "base/kv_compress_rms_norm.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconKvCompressRmsNormLaunch(cnrtQueue_t queue, int cores,
                                      int clusters, const Tensor& kv,
                                      const Tensor& scores, const Tensor& ape,
                                      const Tensor& norm_weight, int64_t ratio,
                                      double epsilon, Tensor& out);

template <>
class Operator<KvCompressRmsNorm, Device::Type::kCambricon>
    : public KvCompressRmsNorm {
 public:
  static bool supports(const Tensor kv, const Tensor scores, const Tensor ape,
                       const Tensor norm_weight, int64_t ratio, double epsilon,
                       const Tensor out) {
    if (kv.device().type() != Device::Type::kCambricon ||
        kv.device().index() < 0 || kv.ndim() != 3 || kv.numel() == 0 ||
        scores.shape() != kv.shape() || ape.ndim() != 2 ||
        norm_weight.ndim() != 1 || out.ndim() != 3 || ratio <= 0 ||
        static_cast<size_t>(ratio) > kv.size(1) || !std::isfinite(epsilon) ||
        epsilon <= 0.0 || !std::isfinite(static_cast<float>(epsilon)) ||
        static_cast<float>(epsilon) == 0.0f)
      return false;
    const auto dtype = kv.dtype();
    if (dtype != DataType::kBFloat16 && dtype != DataType::kFloat16 &&
        dtype != DataType::kFloat32)
      return false;
    for (const auto& tensor : {kv, scores, ape, norm_weight, out})
      if (tensor.device() != kv.device() || tensor.dtype() != dtype ||
          !tensor.IsContiguous())
        return false;
    const size_t dim = norm_weight.size(0);
    return dim > 0 && dim <= 4096 && dim % 32 == 0 &&
           (kv.size(2) == dim || kv.size(2) == 2 * dim) &&
           ape.size(0) == static_cast<size_t>(ratio) &&
           ape.size(1) == kv.size(2) &&
           out.shape() == Tensor::Shape{kv.size(0), kv.size(1) / ratio, dim};
  }

  Operator(const Tensor kv, const Tensor scores, const Tensor ape,
           const Tensor norm_weight, int64_t ratio, double epsilon, Tensor out)
      : KvCompressRmsNorm(kv, scores, ape, norm_weight, ratio, epsilon, out),
        device_(kv.device()) {
    CNRT_CHECK(cnrtDeviceGetAttribute(&cores_, cnrtAttrMcorePerCluster,
                                      device_.index()));
    CNRT_CHECK(cnrtDeviceGetAttribute(&clusters_, cnrtAttrClusterCount,
                                      device_.index()));
  }

  void operator()(const Tensor kv, const Tensor scores, const Tensor ape,
                  const Tensor norm_weight, int64_t ratio, double epsilon,
                  Tensor out) const override {
    if (kv.device() != device_ ||
        !supports(kv, scores, ape, norm_weight, ratio, epsilon, out) ||
        !kv.data() || !scores.data() || !ape.data() || !norm_weight.data() ||
        !out.data())
      throw std::invalid_argument(
          "Invalid Cambricon DeepSeek V4 compressor arguments");
    CambriconKvCompressRmsNormLaunch(static_cast<cnrtQueue_t>(stream_), cores_,
                                     clusters_, kv, scores, ape, norm_weight,
                                     ratio, epsilon, out);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
#endif
