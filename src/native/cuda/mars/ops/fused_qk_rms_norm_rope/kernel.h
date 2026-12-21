#pragma once
#include "base/fused_qk_rms_norm_rope.h"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/ops/fused_qk_rms_norm_rope/rope.cuh"
#include "native/cuda/mars/runtime_.h"
namespace infini::ops {
template <>
class Operator<FusedQkRmsNormRope, Device::Type::kMars> final
    : public FusedQkRmsNormRope {
 public:
  using FusedQkRmsNormRope::FusedQkRmsNormRope;
  bool capture_safe() const override { return true; }
  void operator()(Tensor q, Tensor k, Tensor qw, Tensor kw, float eps,
                  Tensor pos, Tensor cos, Tensor sin) const override {
    if (!q.size(0) || !(q.size(1) + k.size(1))) return;
    auto launch = [&](auto* ptr) {
      using T = std::remove_pointer_t<decltype(ptr)>;
      MarsQkRmsRope<T, false><<<dim3(q.size(0), q.size(1) + k.size(1)), 64, 0,
                                static_cast<hcStream_t>(stream_)>>>(
          static_cast<T*>(q.data()), static_cast<T*>(k.data()),
          static_cast<const T*>(qw.data()), static_cast<const T*>(kw.data()),
          static_cast<const int64_t*>(pos.data()),
          static_cast<const T*>(cos.data()), static_cast<const T*>(sin.data()),
          q.size(1), q.stride(0), k.stride(0), q.stride(1), k.stride(1),
          cos.stride(0), sin.stride(0), eps, nullptr, 0, nullptr, nullptr,
          nullptr, 0);
    };
    if (q.dtype() == DataType::kBFloat16)
      launch(static_cast<__hpcc_bfloat16*>(nullptr));
    else
      launch(static_cast<__half*>(nullptr));
  }
};
}  // namespace infini::ops
