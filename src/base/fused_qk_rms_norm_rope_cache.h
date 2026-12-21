#pragma once
#define INFINI_OPS_HAS_FUSED_QK_RMS_NORM_ROPE_CACHE 1
#include "base/fused_qk_rms_norm_rope.h"

namespace infini::ops {
// In-place Q/K transform and paged KV update. Slots address flattened
// cache rows. Negative slots skip the write. Other slots must be unique.
class FusedQkRmsNormRopeCache : public Operator<FusedQkRmsNormRopeCache> {
 public:
  FusedQkRmsNormRopeCache(Tensor q, Tensor k, const Tensor v, const Tensor qw,
                          const Tensor kw, float eps, const Tensor positions,
                          const Tensor cos, const Tensor sin,
                          const Tensor slots, Tensor kc, Tensor vc) {
    FusedQkRmsNormRope::ValidateLayout(q, k, qw, kw, eps, positions, cos, sin);
    if (q.dtype() != DataType::kBFloat16 || q.size(1) != 8 || k.size(1) != 1 ||
        v.shape() != k.shape() || v.stride(2) != 1 || v.stride(0) < 128 ||
        slots.ndim() != 1 || slots.size(0) != q.size(0) ||
        slots.device() != q.device() || slots.dtype() != DataType::kInt64 ||
        !slots.IsContiguous() || kc.ndim() != 4 || kc.size(0) == 0 ||
        kc.size(1) == 0 || kc.size(2) != 1 || kc.size(3) != 128 ||
        kc.shape() != vc.shape() || !kc.IsContiguous() || !vc.IsContiguous())
      throw std::invalid_argument("Invalid paged QK normalization layout");
    for (auto t : {v, kc, vc})
      if (t.device() != q.device() || t.dtype() != q.dtype())
        throw std::invalid_argument("Incompatible cached QKV tensors");
  }
  virtual void operator()(Tensor q, Tensor k, const Tensor v, const Tensor qw,
                          const Tensor kw, float eps, const Tensor positions,
                          const Tensor cos, const Tensor sin,
                          const Tensor slots, Tensor kc, Tensor vc) const = 0;
};
}  // namespace infini::ops
