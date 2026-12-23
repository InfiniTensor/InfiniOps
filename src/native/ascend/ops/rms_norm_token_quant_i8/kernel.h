#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "acl/acl.h"
#include "aclrtlaunch_rms_norm_token_quant_i8.h"
#include "base/rms_norm_token_quant_i8.h"
#include "native/ascend/error_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<RmsNormTokenQuantI8, Device::Type::kAscend, 0>
    : public RmsNormTokenQuantI8 {
 public:
  static bool supports(const Tensor x, const Tensor gamma, double epsilon,
                       Tensor normalized, Tensor packed, Tensor scale) {
    return x.device().type() == Device::Type::kAscend &&
           x.device() == gamma.device() && x.device() == normalized.device() &&
           x.device() == packed.device() && x.device() == scale.device() &&
           x.ndim() == 2 && x.shape()[0] > 0 && x.shape()[0] <= 64 &&
           x.shape()[1] > 0 && x.shape()[1] <= 4096 && x.shape()[1] % 32 == 0 &&
           gamma.shape() == Tensor::Shape{x.shape()[1]} &&
           normalized.shape() == x.shape() && packed.shape() == x.shape() &&
           scale.shape() == Tensor::Shape{x.shape()[0], 1} &&
           (x.dtype() == DataType::kFloat16 ||
            x.dtype() == DataType::kBFloat16) &&
           normalized.dtype() == x.dtype() && gamma.dtype() == x.dtype() &&
           packed.dtype() == DataType::kInt8 &&
           scale.dtype() == DataType::kFloat32 && x.IsContiguous() &&
           gamma.IsContiguous() && normalized.IsContiguous() &&
           packed.IsContiguous() && scale.IsContiguous() &&
           std::isfinite(static_cast<float>(epsilon)) &&
           static_cast<float>(epsilon) > 0.0f;
  }

  Operator(const Tensor x, const Tensor gamma, double epsilon,
           Tensor normalized, Tensor packed, Tensor scale)
      : RmsNormTokenQuantI8(x, gamma, epsilon, normalized, packed, scale),
        rows_(static_cast<int64_t>(x.shape()[0])),
        cols_(static_cast<int64_t>(x.shape()[1])),
        dtype_code_(x.dtype() == DataType::kFloat16 ? 0 : 1),
        epsilon_(static_cast<float>(epsilon)) {
    if (!supports(x, gamma, epsilon, normalized, packed, scale)) {
      throw std::invalid_argument(
          "unsupported Ascend RMSNorm per-token INT8 operands");
    }
    int32_t device_id = 0;
    int64_t vector_cores = 0;
    ascend::CheckAcl(aclrtGetDevice(&device_id),
                     "RmsNormTokenQuantI8 device query");
    ascend::CheckAcl(
        aclrtGetDeviceInfo(static_cast<uint32_t>(device_id),
                           ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector_cores),
        "RmsNormTokenQuantI8 vector core query");
    block_dim_ = static_cast<uint32_t>(
        std::min(rows_, std::max<int64_t>(1, vector_cores)));
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor x, const Tensor gamma, double, Tensor normalized,
                  Tensor packed, Tensor scale) const override {
    const auto stream = static_cast<aclrtStream>(stream_);
    ascend::CheckAcl(
        aclrtlaunch_rms_norm_token_quant_i8(
            block_dim_, stream, const_cast<void*>(x.data()),
            const_cast<void*>(gamma.data()), normalized.data(), packed.data(),
            scale.data(), rows_, cols_, epsilon_, dtype_code_),
        "RmsNormTokenQuantI8 launch");
  }

 private:
  int64_t rows_;

  int64_t cols_;

  int64_t dtype_code_;

  float epsilon_;

  uint32_t block_dim_{1};
};

}  // namespace infini::ops
