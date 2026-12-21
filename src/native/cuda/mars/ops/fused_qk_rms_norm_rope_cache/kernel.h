#pragma once
#include "base/fused_qk_rms_norm_rope_cache.h"
#include "native/cuda/mars/ops/fused_qk_rms_norm_rope/rope.cuh"
namespace infini::ops {
template <>
class Operator<FusedQkRmsNormRopeCache, Device::Type::kMars> final
    : public FusedQkRmsNormRopeCache {
 public:
  using FusedQkRmsNormRopeCache::FusedQkRmsNormRopeCache;
  bool capture_safe() const override { return true; }
  void operator()(Tensor q, Tensor k, const Tensor v, const Tensor qw,
                  const Tensor kw, float eps, const Tensor positions,
                  const Tensor cos, const Tensor sin, const Tensor slots,
                  Tensor kc, Tensor vc) const override {
    if (!q.size(0)) return;
    using B = __hpcc_bfloat16;
    MarsQkRmsRope<B, true>
        <<<dim3(q.size(0), 9), 64, 0, static_cast<hcStream_t>(stream_)>>>(
            static_cast<B*>(q.data()), static_cast<B*>(k.data()),
            static_cast<const B*>(qw.data()), static_cast<const B*>(kw.data()),
            static_cast<const int64_t*>(positions.data()),
            static_cast<const B*>(cos.data()),
            static_cast<const B*>(sin.data()), 8, q.stride(0), k.stride(0),
            q.stride(1), k.stride(1), cos.stride(0), sin.stride(0), eps,
            static_cast<const B*>(v.data()), v.stride(0),
            static_cast<const int64_t*>(slots.data()),
            static_cast<B*>(kc.data()), static_cast<B*>(vc.data()),
            kc.numel() / 128);
  }
};
}  // namespace infini::ops
