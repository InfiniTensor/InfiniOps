#pragma once
#define INFINI_OPS_HAS_FUSED_QK_RMS_NORM_ROPE_CACHE 1
#include <cmath>
#include <stdexcept>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {
// In-place head-128 RMSNorm followed by full NeoX RoPE. The normalized
// intermediate is rounded to the input dtype before rotation, as in the
// separate operators. Positions must index the supplied read-only caches.
class FusedQkRmsNormRopeCache : public Operator<FusedQkRmsNormRopeCache> {
 public:
  FusedQkRmsNormRopeCache(Tensor q, Tensor k, Tensor qw, Tensor kw, float eps,
                          Tensor positions, Tensor cos, Tensor sin,
                          const Tensor value, const Tensor slots,
                          Tensor key_cache, Tensor value_cache) {
    auto require = [](bool ok) {
      if (!ok)
        throw std::invalid_argument(
            "Invalid FusedQkRmsNormRopeCache tensor contract");
    };
    require(q.ndim() == 3 && k.ndim() == 3);
    require(q.size(0) == k.size(0) && q.size(2) == 128 && k.size(2) == 128);
    require(q.dtype() == DataType::kFloat16 ||
            q.dtype() == DataType::kBFloat16);
    require(std::isfinite(eps) && eps > 0);
    require(q.size(0) <= UINT32_MAX && q.size(1) + k.size(1) <= 65535);
    for (auto x : {q, k}) {
      require(x.dtype() == q.dtype() && x.device() == q.device());
      require(x.stride(2) == 1 && x.stride(1) >= 128);
      require(x.stride(0) >= static_cast<int64_t>(x.size(1)) * x.stride(1));
    }
    for (auto w : {qw, kw}) {
      require(w.ndim() == 1 && w.size(0) == 128 && w.stride(0) == 1);
      require(w.dtype() == q.dtype() && w.device() == q.device());
    }
    require(positions.ndim() == 1 && positions.size(0) == q.size(0));
    require(positions.dtype() == DataType::kInt64 && positions.stride(0) == 1 &&
            positions.device() == q.device());
    for (auto cache : {cos, sin}) {
      require(cache.ndim() == 2 && cache.size(1) == 64 &&
              cache.stride(1) == 1 && cache.stride(0) >= 64);
      require(cache.dtype() == q.dtype() && cache.device() == q.device());
    }
    require(cos.shape() == sin.shape());
    // Nonnegative slots must be unique and refer to allocated cache rows.
    // Negative slots are padding. Normalize Q/K even for padded tokens.
    require(q.dtype() == DataType::kBFloat16 && k.size(1) == 1);
    require(value.shape() == k.shape() && value.dtype() == k.dtype() &&
            value.device() == k.device());
    require(value.stride(2) == 1 && value.stride(0) >= 128);
    require(slots.dtype() == DataType::kInt64 &&
            slots.shape() == positions.shape());
    require(slots.device() == q.device() && slots.stride(0) == 1);
    require(key_cache.shape() == value_cache.shape());
    for (auto cache : {key_cache, value_cache}) {
      require(cache.ndim() == 4 && cache.size(1) == 256 && cache.size(2) == 1 &&
              cache.size(3) == 128);
      require(cache.dtype() == k.dtype() && cache.device() == k.device() &&
              cache.IsContiguous());
    }
  }
  virtual void operator()(Tensor q, Tensor k, Tensor qw, Tensor kw, float eps,
                          Tensor positions, Tensor cos, Tensor sin,
                          const Tensor value, const Tensor slots,
                          Tensor key_cache, Tensor value_cache) const = 0;
};
}  // namespace infini::ops
