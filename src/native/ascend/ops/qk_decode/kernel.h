#pragma once
#include <algorithm>
#include <stdexcept>

#include "base/qk_decode.h"
#include "native/ascend/error_.h"

namespace infini::ops {
#ifdef INFINI_ASCEND_QK_DECODE
extern "C" uint32_t aclrtlaunch_qk_decode(uint32_t, aclrtStream, void*, void*,
                                          void*, void*, void*, void*, void*,
                                          void*, int32_t, float);
#endif

template <>
class Operator<QkDecode, Device::Type::kAscend, 0> : public QkDecode {
 public:
  Operator(const Tensor packed, const Tensor q_weight, const Tensor k_weight,
           const Tensor positions, const Tensor table, float eps, Tensor q,
           Tensor k, Tensor v)
      : QkDecode(packed, q_weight, k_weight, positions, table, eps, q, k, v) {
    const auto n = positions.numel();
    if (n == 0 || n > 16 || positions.dtype() != DataType::kInt64 ||
        positions.device() != packed.device() || !positions.IsContiguous() ||
        packed.shape() != Tensor::Shape{n, 1280} || q_weight.numel() != 128 ||
        k_weight.numel() != 128 || table.ndim() != 2 || table.size(1) != 128 ||
        q.shape() != Tensor::Shape{n, 8, 128} ||
        k.shape() != Tensor::Shape{n, 1, 128} || v.shape() != k.shape() ||
        !(eps > 0)) {
      throw std::invalid_argument("invalid Ascend QkDecode layout");
    }
    for (auto tensor : {packed, q_weight, k_weight, table, q, k, v}) {
      if (tensor.dtype() != DataType::kBFloat16 || !tensor.IsContiguous() ||
          tensor.device() != packed.device())
        throw std::invalid_argument("QkDecode expects contiguous BF16 tensors");
    }
  }
  bool capture_safe() const override { return true; }
  void operator()(const Tensor packed, const Tensor q_weight,
                  const Tensor k_weight, const Tensor positions,
                  const Tensor table, float eps, Tensor q, Tensor k,
                  Tensor v) const override {
#ifdef INFINI_ASCEND_QK_DECODE
    auto ptr = [](const Tensor& t) { return const_cast<void*>(t.data()); };
    const int n = static_cast<int>(positions.numel());
    ascend::CheckAcl(
        aclrtlaunch_qk_decode(std::min(40, 10 * n),
                              static_cast<aclrtStream>(stream_), ptr(packed),
                              ptr(q_weight), ptr(k_weight), ptr(positions),
                              ptr(table), q.data(), k.data(), v.data(), n, eps),
        "QkDecode");
#else
    throw std::runtime_error(
        "Build InfiniOps with INFINI_ASCEND_QK_LIBRARY to use QkDecode");
#endif
  }
};
}  // namespace infini::ops
