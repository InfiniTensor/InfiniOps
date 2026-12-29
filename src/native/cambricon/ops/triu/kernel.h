#ifndef INFINI_OPS_CAMBRICON_TRIU_KERNEL_H_
#define INFINI_OPS_CAMBRICON_TRIU_KERNEL_H_
#include <climits>
#include <cstdint>
#include <stdexcept>

#include "base/triu.h"
#include "native/cambricon/common.h"
#include "native/cambricon/dense_triangle.h"
namespace infini::ops {
template <>
class Operator<Triu, Device::Type::kCambricon> : public Triu {
 public:
  static bool supports(const Tensor x, int64_t, const Tensor y) {
    const auto element_size = x.element_size();
    if (x.device().type() != Device::Type::kCambricon ||
        x.device().index() < 0 ||
        (x.dtype() != DataType::kFloat16 &&
         x.dtype() != DataType::kBFloat16 &&
         x.dtype() != DataType::kFloat32) ||
        y.dtype() != x.dtype() || x.shape() != y.shape() ||
        x.device() != y.device() || x.ndim() < 2 || !x.IsContiguous() ||
        !y.IsContiguous() || !x.data() || !y.data())
      return false;
    size_t count = 1;
    for (auto n : x.shape()) {
      if (!n || n > INT_MAX || count > size_t(INT_MAX) / n) return false;
      count *= n;
    }
    const auto a = reinterpret_cast<uintptr_t>(x.data()),
               b = reinterpret_cast<uintptr_t>(y.data());
    if (a % element_size || b % element_size) return false;
    return a == b || (a > b ? a - b >= count * element_size
                            : b - a >= count * element_size);
  }
  Operator(const Tensor x, int64_t diagonal, Tensor y) : Triu(x, diagonal, y) {}
  void operator()(const Tensor x, int64_t diagonal, Tensor y) const override {
    if (!supports(x, diagonal, y) || x.shape() != input_shape_ ||
        x.strides() != input_strides_ || x.dtype() != input_type_ ||
        y.shape() != out_shape_ || y.strides() != out_strides_ ||
        y.dtype() != out_type_ || x.device().index() != device_index_)
      throw std::invalid_argument(
          "Cambricon Triu prepared metadata changed");
    DenseTriangleLaunch(static_cast<cnrtQueue_t>(stream_), x.data(), y.data(),
                        y.numel(), y.size(-2), y.size(-1), diagonal, false,
                        x.element_size());
    CNRT_CHECK(cnrtGetLastError());
  }

  bool capture_safe() const override { return true; }
};
}  // namespace infini::ops
#endif
