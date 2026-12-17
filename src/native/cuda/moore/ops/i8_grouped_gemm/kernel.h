#pragma once

#include <mudnn_xmma.h>

#include <climits>

#include "base/i8_grouped_gemm.h"

namespace infini::ops {

template <>
class Operator<I8GroupedGemm, Device::Type::kMoore> : public I8GroupedGemm {
 public:
  static bool supports(const Tensor a, const Tensor b, const Tensor a_scale,
                       const Tensor b_scale,
                       const std::vector<int64_t>& offsets, Tensor out) {
    if (a.ndim() != 2 || b.ndim() != 3 || !b.size(0) ||
        offsets.size() != b.size(0) + 1)
      return false;
    const auto m = a.size(0), k = a.size(1), n = b.size(1);
    for (const auto t : {a, b, a_scale, b_scale, out})
      if (t.device() != a.device() || !t.IsContiguous()) return false;
    return m <= INT_MAX && n && n <= INT_MAX && n % 8 == 0 && k &&
           k <= INT_MAX / 16384 && k % 8 == 0 && b.size(2) == k &&
           a.dtype() == DataType::kInt8 && b.dtype() == DataType::kInt8 &&
           a_scale.shape() == Tensor::Shape{m, 1} &&
           b_scale.shape() == Tensor::Shape{b.size(0), n, 1} &&
           a_scale.dtype() == DataType::kFloat32 &&
           b_scale.dtype() == DataType::kFloat32 &&
           out.shape() == Tensor::Shape{m, n} &&
           (out.dtype() == DataType::kFloat16 ||
            out.dtype() == DataType::kBFloat16 ||
            out.dtype() == DataType::kFloat32);
  }

  Operator(const Tensor a, const Tensor b, const Tensor a_scale,
           const Tensor b_scale, const std::vector<int64_t>& offsets,
           Tensor out);

  size_t workspace_size_in_bytes() const override { return bytes_; }

  void operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                  const Tensor b_scale, const std::vector<int64_t>& offsets,
                  Tensor out) const override;

 private:
  mutable musa::dnn::Handle handle_;

  musa::dnn::GroupedMatMul gemm_;

  size_t bytes_;
};

}  // namespace infini::ops
