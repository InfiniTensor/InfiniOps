#pragma once
#include <climits>

#include "base/i8_gemm.h"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {
template <>
class Operator<I8Gemm, Device::Type::kMars> final : public I8Gemm {
 public:
  using I8Gemm::I8Gemm;
  static bool supports(Tensor c, const Tensor a, const Tensor as,
                       const Tensor b, const Tensor bs,
                       const std::optional<Tensor> bias) {
    if (c.device().type() != Device::Type::kMars || c.ndim() != 2 ||
        a.ndim() != 2 || b.ndim() != 2 || c.device() != a.device() ||
        c.device() != b.device() || c.device() != as.device() ||
        c.device() != bs.device() || a.dtype() != DataType::kInt8 ||
        b.dtype() != DataType::kInt8 || as.dtype() != DataType::kFloat32 ||
        bs.dtype() != DataType::kFloat32 || c.dtype() != DataType::kBFloat16)
      return false;
    const auto m = c.size(0), n = c.size(1), k = a.size(1);
    return m <= INT_MAX && n > 0 && n <= INT_MAX && k > 0 &&
           k <= INT_MAX / 16384 && n % 16 == 0 && k % 16 == 0 &&
           a.shape() == Tensor::Shape{m, k} &&
           b.shape() == Tensor::Shape{k, n} && a.IsContiguous() &&
           b.stride(0) == 1 && b.stride(1) == int64_t(k) && c.IsContiguous() &&
           as.shape() == Tensor::Shape{m, 1} &&
           bs.shape() == Tensor::Shape{n, 1} && as.IsContiguous() &&
           bs.IsContiguous() &&
           (!bias ||
            (bias->device() == c.device() && bias->dtype() == c.dtype() &&
             bias->shape() == c.shape() && (m <= 1 || bias->stride(0) == 0) &&
             bias->stride(1) == 1));
  }
  bool capture_safe() const override { return true; }
  void operator()(Tensor c, const Tensor a, const Tensor as, const Tensor b,
                  const Tensor bs,
                  const std::optional<Tensor> bias) const override;
};
}  // namespace infini::ops
