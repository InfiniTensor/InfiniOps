#pragma once
#include "base/silu_and_mul_per_block_quant.h"
namespace infini::ops {
template <>
class Operator<SiluAndMulPerBlockQuant, Device::Type::kMoore>
    : public SiluAndMulPerBlockQuant {
 public:
  using SiluAndMulPerBlockQuant::SiluAndMulPerBlockQuant;
  bool capture_safe() const override { return true; }
  static bool supports(Tensor x, std::optional<Tensor> bound, int64_t group,
                       DataType dtype, bool transpose, Tensor y,
                       Tensor scales) {
    if (bound || dtype != DataType::kInt8 ||
        (group != 64 && group != 128 && group != 192) || x.ndim() != 2 ||
        x.size(1) == 0 || x.size(1) % (2 * group) != 0 ||
        x.dtype() != DataType::kBFloat16 ||
        x.device().type() != Device::Type::kMoore || !x.IsContiguous() ||
        x.device() != y.device() || x.device() != scales.device() ||
        !y.IsContiguous() || y.dtype() != dtype ||
        scales.dtype() != DataType::kFloat32 || !x.data() || !y.data() ||
        !scales.data() || x.size(0) == 0 || x.numel() > size_t(1) << 31 ||
        reinterpret_cast<uintptr_t>(x.data()) % 16 ||
        reinterpret_cast<uintptr_t>(y.data()) % 8)
      return false;
    const size_t rows = x.size(0), width = x.size(1) / 2, n = width / group;
    return y.shape() == Tensor::Shape{rows, width} &&
           scales.shape() == Tensor::Shape{rows, n} &&
           (transpose ? ((rows == 1 || scales.stride(0) == 1) &&
                         (n == 1 || scales.stride(1) == int64_t(rows)))
                      : scales.IsContiguous());
  }
  void operator()(Tensor x, std::optional<Tensor> bound, int64_t group,
                  DataType dtype, bool transpose, Tensor y,
                  Tensor scales) const override;
};
}  // namespace infini::ops
