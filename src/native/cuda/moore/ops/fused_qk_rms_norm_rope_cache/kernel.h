#pragma once
#include "base/fused_qk_rms_norm_rope_cache.h"
#include "native/cuda/moore/ops/fused_qk_rms_norm_rope/kernel.h"

namespace infini::ops {
template <>
class Operator<FusedQkRmsNormRopeCache, Device::Type::kMoore>
    : public FusedQkRmsNormRopeCache {
 public:
  using FusedQkRmsNormRopeCache::FusedQkRmsNormRopeCache;
  bool capture_safe() const override { return true; }
  void operator()(Tensor q, Tensor k, Tensor qw, Tensor kw, float eps,
                  Tensor positions, Tensor cos, Tensor sin, const Tensor value,
                  const Tensor slots, Tensor key_cache,
                  Tensor value_cache) const override {
    if (!q.size(0)) return;
    using T = __mt_bfloat16;
    moore_qk_rope::CacheView<T> cache{static_cast<const int64_t*>(slots.data()),
                                      static_cast<const T*>(value.data()),
                                      static_cast<T*>(key_cache.data()),
                                      static_cast<T*>(value_cache.data()),
                                      value.stride(0),
                                      key_cache.numel() / 128};
    moore_qk_rope::Fused<T, true><<<dim3(q.size(0), q.size(1) + 1), 128, 0,
                                    static_cast<musaStream_t>(stream_)>>>(
        static_cast<const int64_t*>(positions.data()),
        static_cast<T*>(q.data()), static_cast<T*>(k.data()),
        static_cast<const T*>(cos.data()), static_cast<const T*>(sin.data()),
        static_cast<const T*>(qw.data()), static_cast<const T*>(kw.data()),
        q.size(1), q.stride(0), k.stride(0), q.stride(1), k.stride(1),
        cos.stride(0), sin.stride(0), eps, cache);
    const auto status = musaGetLastError();
    if (status != musaSuccess)
      throw std::runtime_error(musaGetErrorString(status));
  }
};
}  // namespace infini::ops
