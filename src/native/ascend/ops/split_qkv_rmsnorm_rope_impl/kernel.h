#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "base/split_qkv_rmsnorm_rope_impl.h"
#include "native/ascend/error_.h"

namespace infini::ops {
#ifdef INFINI_ASCEND_QK_DECODE
extern "C" uint32_t aclrtlaunch_qk_decode_checked(uint32_t, aclrtStream, void*,
                                                  void*, void*, void*, void*,
                                                  void*, void*, void*, int32_t,
                                                  int64_t, float);
#endif

template <>
class Operator<SplitQkvRmsnormRopeImpl, Device::Type::kAscend, 0>
    : public SplitQkvRmsnormRopeImpl {
 public:
  static Tensor Heads(Tensor y, size_t heads) {
    if (y.ndim() != 2 || !y.IsContiguous() || y.size(1) != heads * 128)
      throw std::invalid_argument("invalid split QKV output");
    return Tensor(y.data(), Tensor::Shape{y.size(0), heads, 128}, y.dtype(),
                  y.device());
  }
  Operator(const Tensor packed, const Tensor table, const Tensor positions,
           const Tensor q_weight, const Tensor k_weight,
           const int64_t q_hidden_size, const int64_t kv_hidden_size,
           const int64_t head_dim, const double eps,
           const std::optional<Tensor> q_bias,
           const std::optional<Tensor> k_bias, Tensor q, Tensor k, Tensor v)
      : Operator(packed, q_weight, k_weight, positions, table,
                 static_cast<float>(eps), Heads(q, 8), Heads(k, 1),
                 Heads(v, 1)) {
    if (q_bias || k_bias || q_hidden_size != 1024 || kv_hidden_size != 128 ||
        head_dim != 128)
      throw std::invalid_argument(
          "unsupported SplitQkvRmsnormRopeImpl configuration");
  }
  void operator()(const Tensor packed, const Tensor table,
                  const Tensor positions, const Tensor q_weight,
                  const Tensor k_weight, const int64_t q_hidden_size,
                  const int64_t kv_hidden_size, const int64_t head_dim,
                  const double eps, const std::optional<Tensor> q_bias,
                  const std::optional<Tensor> k_bias, Tensor q, Tensor k,
                  Tensor v) const override {
    if (q_bias || k_bias || q_hidden_size != 1024 || kv_hidden_size != 128 ||
        head_dim != 128)
      throw std::invalid_argument(
          "unsupported SplitQkvRmsnormRopeImpl configuration");
    (*this)(packed, q_weight, k_weight, positions, table,
            static_cast<float>(eps), Heads(q, 8), Heads(k, 1), Heads(v, 1));
  }

  Operator(const Tensor packed, const Tensor q_weight, const Tensor k_weight,
           const Tensor positions, const Tensor table, float eps, Tensor q,
           Tensor k, Tensor v)
      : SplitQkvRmsnormRopeImpl(packed, q_weight, k_weight, positions, table,
                                eps, q, k, v) {
    const auto n = positions.numel();
    if (n == 0 || n > 16 || positions.dtype() != DataType::kInt64 ||
        positions.device() != packed.device() || !positions.IsContiguous() ||
        packed.shape() != Tensor::Shape{n, 1280} || q_weight.numel() != 128 ||
        k_weight.numel() != 128 || table.ndim() != 2 || table.size(1) != 128 ||
        q.shape() != Tensor::Shape{n, 8, 128} ||
        k.shape() != Tensor::Shape{n, 1, 128} || v.shape() != k.shape() ||
        table.size(0) == 0 || !std::isfinite(eps) || !(eps > 0)) {
      throw std::invalid_argument(
          "invalid Ascend SplitQkvRmsnormRopeImpl layout");
    }
    for (auto tensor : {packed, q_weight, k_weight, table, q, k, v}) {
      if (tensor.dtype() != DataType::kBFloat16 || !tensor.IsContiguous() ||
          tensor.device() != packed.device())
        throw std::invalid_argument(
            "SplitQkvRmsnormRopeImpl expects contiguous BF16 tensors");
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
        aclrtlaunch_qk_decode_checked(
            std::min(40, 10 * n), static_cast<aclrtStream>(stream_),
            ptr(packed), ptr(q_weight), ptr(k_weight), ptr(positions),
            ptr(table), q.data(), k.data(), v.data(), n,
            static_cast<int64_t>(table.size(0)), eps),
        "SplitQkvRmsnormRopeImpl");
#else
    throw std::runtime_error(
        "Build InfiniOps with INFINI_ASCEND_BUILD_QK_DECODE=ON to use "
        "SplitQkvRmsnormRopeImpl");
#endif
  }
};
}  // namespace infini::ops
